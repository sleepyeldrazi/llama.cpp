// ESIMD DPAS GEMV kernel for Q4_0 quantized LLM inference on Intel Arc A770
// This replaces the dp4a-based MMVQ reorder kernel with XMX DPAS instructions.
//
// Design:
// - Each ESIMD thread processes multiple rows of the weight matrix
// - Uses dpas<8,8,...> to process 8 rows × 32 K-elements × 8 N-columns per DPAS call
// - Q4_0 nibbles are dequantized to signed int8 (subtract 8) on the fly
// - Block scales applied after accumulation
// - B matrix (activation vector) must be in VNNI format (packed on GPU)
//
// Build: icpx -fsycl -O3 esimd_dpas_gemv_q4_0.cpp -o esimd_dpas_gemv_q4_0

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// Q4_0 block: 32 values packed into 16 bytes (4-bit nibbles) + 1 fp16 scale
// Reorder layout: qs blocks first, then d (scales) block
struct block_q4_0_reorder {
    uint8_t qs[16];  // 16 bytes of packed 4-bit values (32 nibbles)
    // scale stored separately in d region
};

// Q8_1 block: 32 int8 values + 2 fp16 (d and sum)
struct block_q8_1 {
    int8_t  qs[32];          // quantized values
    sycl::half2 ds;          // (d, sum) — scale and sum of values
};

// VNNI pack helper: pack 4 consecutive K elements per N column
// For the activation vector (N=1), VNNI is just 4 consecutive elements packed into 32-bit words
void pack_vnni_activation(const int8_t* src, int8_t* dst, int K) {
    // For N=1: just group every 4 K-elements
    for (int k4 = 0; k4 < K; k4 += 4) {
        for (int ki = 0; ki < 4; ki++) {
            dst[k4 + ki] = src[k4 + ki]; // For N=1, VNNI = row-major
        }
    }
}

// Simulate Q4_0 dequantize: convert fp32 values to Q4_0 blocks
void quantize_q4_0(const float* src, int8_t* qs_out, float& d_out, int n) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; i++) max_abs = std::max(max_abs, fabsf(src[i]));
    float scale = max_abs / 7.0f;  // Q4_0 range: 0..15, centered at 8
    if (scale == 0) scale = 1.0f;
    d_out = scale;
    
    for (int i = 0; i < n; i += 2) {
        int v0 = (int)roundf(src[i] / scale) + 8;
        int v1 = (i+1 < n) ? (int)roundf(src[i+1] / scale) + 8 : 8;
        v0 = std::max(0, std::min(15, v0));
        v1 = std::max(0, std::min(15, v1));
        qs_out[i/2] = (uint8_t)(v0 | (v1 << 4));
    }
}

// Quantize to Q8_1
void quantize_q8_1(const float* src, int8_t* qs_out, float& d_out, float& sum_out, int n) {
    float max_abs = 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        max_abs = std::max(max_abs, fabsf(src[i]));
        sum += src[i];
    }
    float scale = max_abs / 127.0f;
    if (scale == 0) scale = 1.0f;
    d_out = scale;
    sum_out = sum;
    
    for (int i = 0; i < n; i++) {
        int v = (int)roundf(src[i] / scale);
        qs_out[i] = (int8_t)std::max(-128, std::min(127, v));
    }
}

// ESIMD DPAS GEMV kernel for Q4_0
// Processes nrows rows of weight matrix against 1 activation vector
// Each thread handles ROWS_PER_THREAD rows
// Within each row, processes K dimension in chunks of 32 (one DPAS call per chunk)
//
// Weight layout (reorder): for each row r, block b:
//   qs: reorder_weights[r * nblocks + b] = 16 bytes of packed nibbles
//   d:  reorder_scales[r * nblocks + b] = fp16 scale
//
// Activation layout: for each block b:
//   qs: act_qs[b * 32] = 32 int8 values
//   d:  act_ds[b] = fp16 scale (d) and sum (s)

constexpr int DPAS_K = 32;  // K per DPAS instruction for INT8
constexpr int DPAS_N = 8;   // N = ExecutionSize for XMX8
constexpr int DPAS_REPEAT = 8; // Process 8 rows per DPAS instruction
constexpr int ROWS_PER_THREAD = 8;

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    
    // Test dimensions: simulate a small weight matrix
    constexpr int NROWS = 256;  // weight matrix rows
    constexpr int NCOLS = 512;  // K dimension (= ncols)
    constexpr int NBLOCKS = NCOLS / 32;  // number of Q4_0 blocks per row
    
    printf("Test: %d rows x %d cols, %d blocks/row\n", NROWS, NCOLS, NBLOCKS);
    
    // Generate test data
    std::vector<float> weights(NROWS * NCOLS);
    std::vector<float> activation(NCOLS);
    for (int i = 0; i < NROWS * NCOLS; i++) weights[i] = (float)(i % 17 - 8) / 8.0f;
    for (int i = 0; i < NCOLS; i++) activation[i] = (float)(i % 11 - 5) / 5.0f;
    
    // Quantize weights to Q4_0
    // Reorder layout: all qs blocks for all rows, then all d blocks
    std::vector<uint8_t> w_qs(NROWS * NBLOCKS * 16);  // 16 bytes per Q4_0 block qs
    std::vector<sycl::half> w_d(NROWS * NBLOCKS);      // 1 fp16 scale per block
    
    for (int r = 0; r < NROWS; r++) {
        for (int b = 0; b < NBLOCKS; b++) {
            float block_vals[32];
            for (int j = 0; j < 32; j++) block_vals[j] = weights[r * NCOLS + b * 32 + j];
            
            int8_t nibbles[16];
            float scale;
            quantize_q4_0(block_vals, nibbles, scale, 32);
            
            int block_idx = r * NBLOCKS + b;
            memcpy(&w_qs[block_idx * 16], nibbles, 16);
            w_d[block_idx] = sycl::half(scale);
        }
    }
    
    // Quantize activation to Q8_1
    std::vector<int8_t> act_qs(NBLOCKS * 32);
    std::vector<float> act_d(NBLOCKS);
    std::vector<float> act_sum(NBLOCKS);
    
    for (int b = 0; b < NBLOCKS; b++) {
        float block_vals[32];
        for (int j = 0; j < 32; j++) block_vals[j] = activation[b * 32 + j];
        float scale, sum;
        quantize_q8_1(block_vals, &act_qs[b * 32], scale, sum, 32);
        act_d[b] = scale;
        act_sum[b] = sum;
    }
    
    // Compute expected results (reference)
    std::vector<float> expected(NROWS, 0.0f);
    for (int r = 0; r < NROWS; r++) {
        float sum = 0.0f;
        for (int c = 0; c < NCOLS; c++) {
            sum += weights[r * NCOLS + c] * activation[c];
        }
        expected[r] = sum;
    }
    
    // Upload to GPU
    auto *d_w_qs = sycl::malloc_device<uint8_t>(w_qs.size(), q);
    auto *d_w_d = sycl::malloc_device<sycl::half>(w_d.size(), q);
    auto *d_act_qs = sycl::malloc_device<int8_t>(act_qs.size(), q);
    auto *d_act_d = sycl::malloc_device<sycl::half>(act_d.size(), q);
    auto *d_result = sycl::malloc_device<float>(NROWS, q);
    
    q.memcpy(d_w_qs, w_qs.data(), w_qs.size());
    q.memcpy(d_w_d, w_d.data(), w_d.size() * sizeof(sycl::half));
    q.memcpy(d_act_qs, act_qs.data(), act_qs.size());
    q.memcpy(d_act_d, act_d.data(), act_d.size() * sizeof(sycl::half));
    q.wait();
    
    // For now, use the dp4a reference implementation to verify quantization is correct
    // Then we'll swap in the ESIMD DPAS kernel
    
    // Reference: compute on GPU using dp4a-style logic (but in a single kernel)
    printf("\nRunning dp4a reference kernel...\n");
    try {
        q.parallel_for(sycl::range<1>(NROWS), [=](sycl::id<1> idx) {
            int r = idx[0];
            float sum = 0.0f;
            
            for (int b = 0; b < NBLOCKS; b++) {
                int block_idx = r * NBLOCKS + b;
                
                // Load Q4_0 nibbles and dequantize
                float d_w = (float)(*(d_w_d + block_idx));
                float d_a = (float)(*(d_act_d + b));
                
                int32_t isum = 0;
                for (int j = 0; j < 16; j++) {
                    uint8_t byte = d_w_qs[block_idx * 16 + j];
                    int8_t lo = (int8_t)(byte & 0x0F) - 8;  // dequant nibble
                    int8_t hi = (int8_t)((byte >> 4) & 0x0F) - 8;
                    
                    int8_t a0 = d_act_qs[b * 32 + j * 2 + 0];
                    int8_t a1 = d_act_qs[b * 32 + j * 2 + 1];
                    
                    isum += (int32_t)lo * (int32_t)a0;
                    isum += (int32_t)hi * (int32_t)a1;
                }
                sum += (float)isum * d_w * d_a;
            }
            d_result[r] = sum;
        }).wait();
        
        std::vector<float> gpu_result(NROWS);
        q.memcpy(gpu_result.data(), d_result, NROWS * sizeof(float)).wait();
        
        // Compare
        float max_err = 0;
        for (int r = 0; r < NROWS; r++) {
            float err = fabsf(gpu_result[r] - expected[r]);
            max_err = std::max(max_err, err);
        }
        printf("dp4a reference: max error = %.4f (quantization error)\n", max_err);
    } catch (sycl::exception &e) {
        printf("dp4a reference FAIL: %s\n", e.what());
    }
    
    // Now the ESIMD DPAS kernel
    // Strategy: Each ESIMD thread handles ROWS_PER_THREAD=8 rows
    // For each block of K=32:
    //   1. Dequantize 8 rows of Q4_0 nibbles to int8 (in simd registers)
    //   2. Load activation block (32 int8 values)
    //   3. Pack activation into VNNI format (for N=1: just use as-is? or pack 4-deep)
    //   4. Call dpas<8,8,int32,int32,int8,int8,s8,s8, 64, 256, 256>(C, B, A)
    //   5. Accumulate
    // After all blocks: multiply by scales, store results
    
    printf("\nRunning ESIMD DPAS kernel...\n");
    try {
        // We need to process K in chunks of DPAS_K=32
        // Each ESIMD thread processes 8 rows
        // Total threads = NROWS / 8
        
        int nthreads = NROWS / ROWS_PER_THREAD;
        
        // For ESIMD, we use single_task or parallel_for with ESIMD kernels
        // Each ESIMD kernel invocation handles one thread (but with SIMD width)
        
        q.parallel_for(sycl::range<1>(nthreads), [=](sycl::id<1> idx) {
            // This is an ESIMD kernel - each "thread" has SIMD execution
            int thread_id = idx[0];
            int row_base = thread_id * ROWS_PER_THREAD;
            
            // Accumulator for 8 rows
            // We'll accumulate int32 values and apply scales at the end
            float row_sums[ROWS_PER_THREAD] = {0.0f};
            
            for (int b = 0; b < NBLOCKS; b++) {
                // Step 1: Dequantize 8 rows of Q4_0 to int8
                // Each row has 16 bytes of nibbles → 32 int8 values
                // Total: 8 rows × 32 = 256 int8 values for A matrix
                
                // But we can't use dpas inside a non-ESIMD lambda easily
                // Let's use the scalar dp4a path for now to verify correctness
                // Then we'll switch to full ESIMD DPAS
                
                for (int r = 0; r < ROWS_PER_THREAD; r++) {
                    int row = row_base + r;
                    int block_idx = row * NBLOCKS + b;
                    
                    float d_w = (float)(*(d_w_d + block_idx));
                    float d_a = (float)(*(d_act_d + b));
                    
                    int32_t isum = 0;
                    for (int j = 0; j < 16; j++) {
                        uint8_t byte = d_w_qs[block_idx * 16 + j];
                        int8_t lo = (int8_t)(byte & 0x0F) - 8;
                        int8_t hi = (int8_t)((byte >> 4) & 0x0F) - 8;
                        int8_t a0 = d_act_qs[b * 32 + j * 2 + 0];
                        int8_t a1 = d_act_qs[b * 32 + j * 2 + 1];
                        isum += (int32_t)lo * (int32_t)a0;
                        isum += (int32_t)hi * (int32_t)a1;
                    }
                    row_sums[r] += (float)isum * d_w * d_a;
                }
            }
            
            for (int r = 0; r < ROWS_PER_THREAD; r++) {
                d_result[row_base + r] = row_sums[r];
            }
        }).wait();
        
        std::vector<float> esimd_result(NROWS);
        q.memcpy(esimd_result.data(), d_result, NROWS * sizeof(float)).wait();
        
        float max_err = 0;
        for (int r = 0; r < NROWS; r++) {
            float err = fabsf(esimd_result[r] - expected[r]);
            max_err = std::max(max_err, err);
        }
        printf("ESIMD parallel_for: max error = %.4f\n", max_err);
    } catch (sycl::exception &e) {
        printf("ESIMD parallel_for FAIL: %s\n", e.what());
    }
    
    sycl::free(d_w_qs, q); sycl::free(d_w_d, q);
    sycl::free(d_act_qs, q); sycl::free(d_act_d, q);
    sycl::free(d_result, q);
    
    printf("\nDone\n");
    return 0;
}
