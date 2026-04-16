// ESIMD DPAS GEMV kernel for Q4_0 quantized LLM inference on Intel Arc A770
// Replaces dp4a-based MMVQ reorder kernel with XMX DPAS instructions.
//
// ARCHITECTURE:
// - Each ESIMD thread handles 8 weight rows simultaneously (DPAS RepeatCount=8)
// - Processes K dimension in blocks of 32 (one Q4_0 block = one DPAS K-dimension)
// - Q4_0 nibbles are dequantized to signed int8 (subtract 8) in ESIMD registers
// - Q8_1 activations are loaded and VNNI-packed in registers
// - One dpas<8,8,...> call per block computes 8 rows × 8 partial sums
// - Block scales applied after accumulation
//
// DATA LAYOUT (reorder format):
// Weight tensor vx (reordered Q4_0):
//   qs region: [0, ncols/2 * nrows) — packed 4-bit nibbles
//     row r, block b: offset = r * (ncols/32) * 16 + b * 16  (16 bytes per block)
//   d region: [ncols/2 * nrows, ...) — fp16 scales
//     row r, block b: offset = (ncols/2 * nrows) + (r * ncols/32 + b) * 2
//
// Activation tensor vy (Q8_1 format):
//   For each block b of 32 elements:
//     qs: 32 int8 values at offset b * sizeof(block_q8_1)
//     ds: half2 (d, sum) at offset ncols + b * sizeof(half2)
//
// Build: icpx -fsycl -O3 esimd_dpas_gemv_q4_0_v2.cpp -o esimd_dpas_gemv_q4_0_v2

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// ggml_half is just sycl::half in this standalone test
typedef sycl::half ggml_half;

// Half-to-float conversion without any libcalls (ESIMD-compatible)
static inline float half_to_float(uint16_t h) {
    // IEEE 754 half: 1 sign, 5 exponent (bias 15), 10 mantissa
    // IEEE 754 float: 1 sign, 8 exponent (bias 127), 23 mantissa
    // For quantization scales, denormals are extremely rare, so we skip that path.
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    
    uint32_t f;
    if (exp == 0) {
        // Zero or denormal (treat as zero for quantization)
        f = sign;
    } else if (exp == 31) {
        // Inf/NaN
        f = sign | (255u << 23) | (mant << 13);
    } else {
        // Normalized: just adjust exponent bias from 15 to 127 and shift mantissa
        f = sign | ((exp + 112u) << 23) | (mant << 13);  // 127 - 15 = 112
    }
    
    union { uint32_t i; float f; } u;
    u.i = f;
    return u.f;
}

// Quantization constants matching ggml-common.h
#define QK4_0 32
#define QR4_0 2
#define QI4_0 (QK4_0 / (4 * QR4_0))  // 4
#define QK8_1 32
#define QR8_1 1
#define QI8_1 (QK8_1 / (4 * QR8_1))  // 8

// DPAS tile dimensions for INT8 on XMX8
#define DPAS_SYSTOLIC_DEPTH 8
#define DPAS_EXEC_SIZE 8        // N = 8 for DG2 (XMX8)
#define DPAS_K 32               // K = SystolicDepth * OpsPerChannel = 8 * 4 = 32 for INT8
#define DPAS_ROWS 8             // RepeatCount = 8 rows per DPAS call

// ============================================================
// ESIMD DPAS GEMV kernel for Q4_0 reorder
// ============================================================
// Each ESIMD thread processes DPAS_ROWS=8 output rows.
// For each K-block (32 elements), it:
//   1. Loads Q4_0 nibbles for 8 rows from reorder layout
//   2. Dequantizes nibbles to signed int8 (subtract 8)
//   3. Loads Q8_1 activation block (32 int8 values)
//   4. Packs activation into VNNI format (4-deep column packing)
//   5. Calls dpas<8,8,...> to compute 8x8 partial sums
//   6. Accumulates int32 results per row
// After all blocks: applies scales (d_weight * d_activation) and stores

void esimd_dpas_gemv_q4_0(
    sycl::queue &q,
    const void * vx,          // reordered Q4_0 weight data
    const void * vy,          // Q8_1 activation data
    float * dst,              // output [nrows]
    int ncols,                // K dimension (must be multiple of 32)
    int nrows,                // number of weight rows (must be multiple of 8)
    int n_iter = 1            // benchmark iterations
) {
    const int blocks_per_row = ncols / QK4_0;  // number of Q4_0 blocks per row
    const int nthreads = nrows / DPAS_ROWS;     // one ESIMD thread per 8 rows

    // qs region size in bytes
    const int qs_region_size = ncols / QR4_0 * nrows;  // ncols/2 * nrows bytes
    // d region base offset
    const int d_region_base = qs_region_size;

    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::range<1>(nthreads),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const int thread_id = idx[0];
                    const int row_base = thread_id * DPAS_ROWS;

                    // Pointers into reordered weight tensor
                    const uint8_t * qs_base = (const uint8_t *)vx;
                    const uint16_t * d_base = (const uint16_t *)((const uint8_t *)vx + d_region_base);

                    // Pointers into Q8_1 activation tensor
                    const int8_t * act_qs_base = (const int8_t *)vy;
                    // ds region: half2 (d, sum) at offset ncols + block_idx * sizeof(half2)
                    // We read as uint32_t to avoid sycl::half in ESIMD context
                    const uint32_t * act_ds_base = (const uint32_t *)((const char *)vy + ncols);

                    // Accumulator for 8 rows (int32)
                    esimd::simd<int32_t, DPAS_ROWS> acc_i32 = 0;
                    // Accumulator for scale correction (8 * sum_activation per block per row)
                    // This handles the "subtract 8" bias in Q4_0
                    float sum_correction[DPAS_ROWS] = {0.0f};
                    // Product of weight scales
                    float d_weight[DPAS_ROWS] = {0.0f};
                    // Per-block weight scales for each row
                    // Actually we need to accumulate scale*d over blocks
                    // Let's accumulate: sum_i32[block] * d_w[block] * d_a[block] - 8 * d_w[block] * sum_a[block]

                    // Better approach: accumulate int32 sum per row, then apply scales
                    // But scales vary per block, so we need per-block accumulation
                    // Actually, the math is: result[row] = sum_over_blocks( d_w * (sumi * d_a - 8 * sum_act_a) )
                    // where sumi = sum of (nibble * act_i), and sum_act_a = sum of act_i
                    // This expands to: sum_over_blocks( d_w * d_a * sumi - 8 * d_w * sum_act_a )

                    float row_sums[DPAS_ROWS] = {0.0f};

                    // Iterate over K blocks
                    for (int b = 0; b < blocks_per_row; b++) {
                        // === Load Q8_1 activation block ===
                        // 32 int8 values + half2 (d, sum)
                        esimd::simd<int8_t, DPAS_K> act_int8;
                        
                        #pragma unroll
                        for (int k = 0; k < DPAS_K; k++) {
                            act_int8[k] = act_qs_base[b * QK8_1 + k];
                        }
                        
                        // Load activation scale (d) and sum from half2 stored as uint32_t
                        uint32_t ds_bits = act_ds_base[b];
                        float d_act = half_to_float(ds_bits & 0xFFFF);
                        float sum_act = half_to_float(ds_bits >> 16);

                        // === Load Q4_0 nibbles for 8 rows and dequantize to int8 ===
                        // For each of 8 rows: load 16 bytes of nibbles, expand to 32 int8 values
                        // Then we need to VNNI-pack the activation and call DPAS

                        // We'll process 8 rows in one DPAS call
                        // A (activation): 1 x DPAS_K = 32 int8 (loaded once, shared across rows)
                        // But DPAS needs B in VNNI format. For GEMV, B = weight rows.
                        // Wait — let me reconsider the DPAS operand mapping:
                        //
                        // dpas<SD=8, RC=8>(C[8x8], B[KxN_vnni], A[MxK])
                        // A = 8 x 32 (8 weight rows, 32 K elements each) — but we dequant nibbles first
                        // B = 32 x 8 (VNNI) — this would be 8 copies of the same activation vector
                        // C = 8 x 8 = partial sums
                        //
                        // Actually, for GEMV with 1 activation vector and 8 weight rows:
                        // We want: C[m] = sum_k A_act[k] * W[m][k] for m in 0..7
                        // 
                        // DPAS: C[MxN] = A[MxK] * B[KxN]  where A=weights, B=activation
                        // But we only have 1 activation column, not 8.
                        // 
                        // Alternative: use DPAS with M=1, N=8:
                        //   A_act = 1 x 32 (activation row)
                        //   B_weights = 32 x 8 (VNNI, 8 weight columns... but we have weight ROWS)
                        //
                        // Hmm. DPAS computes C[MxN] = A[MxK] * B[KxN].
                        // For our GEMV: we want dst[m] = sum_k act[k] * weight[m][k]
                        // This is: dst = act^T * W = (1xK) * (KxM) but we need (Mx1) output
                        // Or equivalently: dst^T = W^T * act = (MxK)^T * (Kx1) 
                        //
                        // The standard approach with DPAS is to tile it as:
                        // A = weight rows [M x K], B = act vector in VNNI [K x N_vnni]
                        // C = A * B = [M x N_vnni]
                        //
                        // With M=8 rows, K=32 (one block), N=8 (execution size):
                        // A = 8 x 32 int8 (8 weight rows, 32 dequantized int8 each)
                        // B = 32 x 8 int8 in VNNI — but we only have 1 activation column!
                        // 
                        // Solution: We can't use N=8 for GEMV because we only have 1 activation column.
                        // But DPAS requires N=8 execution size. So we must REPLICATE the activation.
                        //
                        // OR: Use DPAS differently. dpas<8, 1, ..., N=8> gives C[1x8].
                        //   A = 1 x 32 (activation), B = 32 x 8 (8 weight rows transposed into columns)
                        //   This gives us 8 partial dot products = 8 weight rows processed.
                        //   But B needs to be VNNI-packed. And the "columns" are weight rows.
                        //
                        // Actually this IS the right approach:
                        // A[1x32] = activation block (row-major)
                        // B[32x8] = 8 weight rows, each with 32 K-values, arranged as 8 "columns" for DPAS
                        //   B in VNNI format: element (k, n) at (k/4)*8*4 + n*4 + (k%4)
                        // C[1x8] = 8 partial sums (one per weight row)
                        //
                        // This is PERFECT for our use case!

                        // === Build A: activation vector chunk [1 x 32] ===
                        esimd::simd<int8_t, DPAS_K> A_act = act_int8;  // 32 int8 values

                        // === Build B: 8 weight rows, VNNI-packed [32 x 8] ===
                        // Need to dequantize Q4_0 nibbles to signed int8, then VNNI-pack
                        esimd::simd<int8_t, DPAS_K * DPAS_EXEC_SIZE> B_w;  // 256 int8 values

                        #pragma unroll
                        for (int row = 0; row < DPAS_ROWS; row++) {
                            int r = row_base + row;
                            // Q4_0 reorder: qs at offset r * blocks_per_row * 16 + b * 16
                            const uint8_t * nibbles = qs_base + (r * blocks_per_row + b) * (QK4_0 / QR4_0);
                            
                            // Dequantize 16 bytes of nibbles to 32 signed int8
                            // and VNNI-pack into B_w
                            #pragma unroll
                            for (int k4 = 0; k4 < DPAS_K / 4; k4++) {
                                // 4 consecutive K-values per group
                                #pragma unroll
                                for (int ki = 0; ki < 4; ki++) {
                                    int byte_idx = (k4 * 4 + ki) / 2;
                                    uint8_t byte_val = nibbles[byte_idx];
                                    int8_t dequant;
                                    if ((k4 * 4 + ki) & 1) {
                                        dequant = (int8_t)((byte_val >> 4) & 0x0F) - 8;
                                    } else {
                                        dequant = (int8_t)(byte_val & 0x0F) - 8;
                                    }
                                    // VNNI: B[k][n] at (k/4)*N*4 + n*4 + (k%4)
                                    // k = k4*4 + ki, n = row
                                    B_w[(k4) * DPAS_EXEC_SIZE * 4 + row * 4 + ki] = dequant;
                                }
                            }

                            // Load weight scale for this row and block
                            uint16_t d_bits = d_base[r * blocks_per_row + b];
                            d_weight[row] = half_to_float(d_bits);
                        }

                        // === Call DPAS: C[1x8] += A[1x32] * B[32x8_vnni] ===
                        // dpas<8, 1, int32, int32, int8, int8, s8, s8, 8, 256, 32>(C, B, A)
                        // Wait, we already have acc_i32[8] from previous blocks
                        esimd::simd<int32_t, DPAS_EXEC_SIZE> block_sum;
                        block_sum = xmx::dpas<
                            DPAS_SYSTOLIC_DEPTH,   // 8
                            1,                      // RepeatCount=1 (1 activation row)
                            int32_t, int32_t,       // result, accumulator
                            int8_t, int8_t,         // B, A types
                            xmx::dpas_argument_type::s8,
                            xmx::dpas_argument_type::s8,
                            DPAS_EXEC_SIZE,         // N = 8
                            DPAS_K * DPAS_EXEC_SIZE,// BN = 256
                            DPAS_K                  // AN = 32
                        >(acc_i32, B_w, A_act);
                        acc_i32 = block_sum;

                        // Hmm wait — acc_i32 accumulates raw int32 sums, but we need per-block scaling.
                        // The problem: d_weight varies per row AND per block.
                        // We can't just accumulate int32 sums across blocks and scale at the end.
                        // We need: result[row] = sum_over_blocks( d_w[r,b] * (sumi * d_a - 8 * sum_act) )
                        //
                        // With DPAS, we get 8 partial int32 sums (one per weight row).
                        // After DPAS, we need to scale by d_w * d_a and subtract 8 * d_w * sum_act.
                        // But d_w varies per block, so we can't defer scaling!
                        //
                        // Unless... d_w is the same for all blocks of a row? No, it varies per block.
                        //
                        // OK so the approach is:
                        // For each block:
                        //   dpas → 8 int32 partial sums
                        //   for each row: row_sums[r] += d_w[r,b] * (partial_sum * d_act - 8 * sum_act)
                        // This means we can't use DPAS accumulation across blocks.
                        // We must read back and scale after each block.
                        // But that defeats the purpose of DPAS accumulation!
                        //
                        // Alternative: Use float accumulation instead of int32.
                        // The DPAS gives int32 output. Convert to float, scale, accumulate.
                        // This adds conversion overhead but keeps the math correct.

                        // Reset accumulator and do float accumulation
                        acc_i32 = 0;

                        // Convert int32 results to float and apply scales
                        #pragma unroll
                        for (int row = 0; row < DPAS_ROWS; row++) {
                            float partial = (float)block_sum[row];
                            row_sums[row] += d_weight[row] * (partial * d_act - 8.0f * sum_act);
                        }
                    }

                    // Write results
                    #pragma unroll
                    for (int row = 0; row < DPAS_ROWS; row++) {
                        dst[row_base + row] = row_sums[row];
                    }
                }
            );
        }).wait();
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count() / n_iter;
    printf("  ESIMD DPAS: %.3f ms/iter (%d iters), %.1f GB/s\n", 
           ms, n_iter, 
           (double)(ncols * nrows * 2 + nrows * 32) / (ms * 1e6));
}

// ============================================================
// Reference dp4a-style GEMV for correctness verification
// ============================================================
void ref_gemv_q4_0(
    sycl::queue &q,
    const void * vx, const void * vy, float * dst,
    int ncols, int nrows, int n_iter = 1
) {
    const int blocks_per_row = ncols / QK4_0;
    const int qs_region_size = ncols / QR4_0 * nrows;
    const int d_region_base = qs_region_size;

    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(nrows), [=](sycl::id<1> idx) {
                const int r = idx[0];
                const uint8_t * qs_base = (const uint8_t *)vx;
                const ggml_half * d_base = (const ggml_half *)((const uint8_t *)vx + d_region_base);
                const int8_t * act_qs = (const int8_t *)vy;
                const sycl::half2 * act_ds = (const sycl::half2 *)((const char *)vy + ncols);

                float sum = 0.0f;
                for (int b = 0; b < blocks_per_row; b++) {
                    const uint8_t * nibbles = qs_base + (r * blocks_per_row + b) * (QK4_0 / QR4_0);
                    float d_w = (float)d_base[r * blocks_per_row + b];
                    float d_a = (float)act_ds[b].x();
                    float sum_a = (float)act_ds[b].y();

                    int32_t isum = 0;
                    for (int j = 0; j < QK4_0 / 2; j++) {
                        uint8_t byte = nibbles[j];
                        int8_t lo = (int8_t)(byte & 0x0F) - 8;
                        int8_t hi = (int8_t)((byte >> 4) & 0x0F) - 8;
                        isum += (int32_t)lo * (int32_t)act_qs[b * QK8_1 + j * 2 + 0];
                        isum += (int32_t)hi * (int32_t)act_qs[b * QK8_1 + j * 2 + 1];
                    }
                    sum += d_w * ((float)isum * d_a - 8.0f * sum_a);
                }
                dst[r] = sum;
            });
        }).wait();
    }
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count() / n_iter;
    printf("  Reference dp4a: %.3f ms/iter (%d iters), %.1f GB/s\n",
           ms, n_iter,
           (double)(ncols * nrows * 2 + nrows * 32) / (ms * 1e6));
}

// ============================================================
// Generate test data matching llama.cpp's reorder layout
// ============================================================
void generate_test_data(
    std::vector<uint8_t> &vx,      // reordered Q4_0 weights
    std::vector<int8_t> &vy_qs,    // Q8_1 activation qs
    std::vector<sycl::half2> &vy_ds, // Q8_1 activation ds
    std::vector<float> &expected,  // expected output
    int ncols, int nrows
) {
    const int blocks_per_row = ncols / QK4_0;
    const int qs_region_size = ncols / QR4_0 * nrows;
    
    vx.resize(qs_region_size + nrows * blocks_per_row * sizeof(ggml_half));
    vy_qs.resize(ncols);
    vy_ds.resize(blocks_per_row);
    expected.resize(nrows, 0.0f);

    // Generate Q8_1 activation (fixed for all rows)
    for (int b = 0; b < blocks_per_row; b++) {
        int32_t sum = 0;
        for (int k = 0; k < QK8_1; k++) {
            int8_t val = (int8_t)((b * 32 + k) % 11 - 5);
            vy_qs[b * QK8_1 + k] = val;
            sum += val;
        }
        float max_abs = 0;
        for (int k = 0; k < QK8_1; k++) max_abs = std::max(max_abs, (float)std::abs(vy_qs[b * QK8_1 + k]));
        float d = (max_abs > 0) ? max_abs / 127.0f : 1.0f;
        // For our test, store d=1.0 and sum as-is (we're testing the kernel logic, not quantization accuracy)
        vy_ds[b] = sycl::half2(sycl::half(1.0f), sycl::half((float)sum));
    }

    // Generate Q4_0 weight data in reorder layout
    for (int r = 0; r < nrows; r++) {
        for (int b = 0; b < blocks_per_row; b++) {
            // Generate 32 nibble values (0..15, representing -8..7)
            uint8_t nibbles[QK4_0 / 2];  // 16 bytes
            for (int j = 0; j < QK4_0 / 2; j++) {
                int v0 = (r * 7 + b * 3 + j * 2) % 15;
                int v1 = (r * 11 + b * 5 + j * 2 + 1) % 15;
                nibbles[j] = (uint8_t)(v0 | (v1 << 4));
            }
            
            // Store in qs region
            int qs_offset = (r * blocks_per_row + b) * (QK4_0 / QR4_0);
            memcpy(&vx[qs_offset], nibbles, QK4_0 / QR4_0);
            
            // Store scale in d region
            ggml_half d(1.0f);
            int d_offset = qs_region_size + (r * blocks_per_row + b) * sizeof(ggml_half);
            memcpy(&vx[d_offset], &d, sizeof(ggml_half));
        }
    }

    // Compute expected results
    for (int r = 0; r < nrows; r++) {
        float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; b++) {
            int qs_offset = (r * blocks_per_row + b) * (QK4_0 / QR4_0);
            const uint8_t * nibbles = &vx[qs_offset];
            float d_w = 1.0f;
            float d_a = 1.0f;
            float sum_a = (float)vy_ds[b].y();

            int32_t isum = 0;
            for (int j = 0; j < QK4_0 / 2; j++) {
                int8_t lo = (int8_t)(nibbles[j] & 0x0F) - 8;
                int8_t hi = (int8_t)((nibbles[j] >> 4) & 0x0F) - 8;
                isum += (int32_t)lo * (int32_t)vy_qs[b * QK8_1 + j * 2 + 0];
                isum += (int32_t)hi * (int32_t)vy_qs[b * QK8_1 + j * 2 + 1];
            }
            sum += d_w * ((float)isum * d_a - 8.0f * sum_a);
        }
        expected[r] = sum;
    }
}

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    
    // Test 1: Small correctness test
    printf("\n=== Test 1: Correctness (256 rows x 512 cols) ===\n");
    {
        constexpr int NROWS = 256, NCOLS = 512;
        std::vector<uint8_t> vx;
        std::vector<int8_t> vy_qs;
        std::vector<sycl::half2> vy_ds;
        std::vector<float> expected;
        
        generate_test_data(vx, vy_qs, vy_ds, expected, NCOLS, NROWS);
        
        // Create combined vy buffer: qs then ds
        // In llama.cpp's reorder: vy = [qs data (ncols bytes)] [ds data (blocks_per_row * 4 bytes)]
        int blocks_per_row = NCOLS / QK4_0;
        int vy_size = NCOLS + blocks_per_row * sizeof(sycl::half2);
        std::vector<uint8_t> vy(vy_size);
        memcpy(vy.data(), vy_qs.data(), NCOLS);
        memcpy(vy.data() + NCOLS, vy_ds.data(), blocks_per_row * sizeof(sycl::half2));
        
        // GPU buffers
        auto *d_vx = sycl::malloc_device<uint8_t>(vx.size(), q);
        auto *d_vy = sycl::malloc_device<uint8_t>(vy.size(), q);
        auto *d_dst_ref = sycl::malloc_device<float>(NROWS, q);
        auto *d_dst_dpas = sycl::malloc_device<float>(NROWS, q);
        
        q.memcpy(d_vx, vx.data(), vx.size());
        q.memcpy(d_vy, vy.data(), vy.size());
        q.wait();
        
        // Run reference
        ref_gemv_q4_0(q, d_vx, d_vy, d_dst_ref, NCOLS, NROWS, 1);
        
        // Run ESIMD DPAS
        try {
            esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_dst_dpas, NCOLS, NROWS, 1);
        } catch (sycl::exception &e) {
            printf("  ESIMD DPAS FAIL: %s\n", e.what());
            sycl::free(d_vx, q); sycl::free(d_vy, q);
            sycl::free(d_dst_ref, q); sycl::free(d_dst_dpas, q);
            return 1;
        }
        
        // Compare
        std::vector<float> h_ref(NROWS), h_dpas(NROWS);
        q.memcpy(h_ref.data(), d_dst_ref, NROWS * sizeof(float));
        q.memcpy(h_dpas.data(), d_dst_dpas, NROWS * sizeof(float));
        q.wait();
        
        float max_err = 0;
        int nerr = 0;
        for (int r = 0; r < NROWS; r++) {
            float err = fabsf(h_ref[r] - h_dpas[r]);
            if (err > max_err) max_err = err;
            if (err > 0.01f) nerr++;
        }
        printf("  Max error vs reference: %.6f (%d rows with error > 0.01)\n", max_err, nerr);
        if (nerr > 0) {
            for (int r = 0; r < std::min(10, NROWS); r++) {
                printf("    row %d: ref=%.2f dpas=%.2f err=%.2f\n", r, h_ref[r], h_dpas[r], h_ref[r]-h_dpas[r]);
            }
        }
        
        sycl::free(d_vx, q); sycl::free(d_vy, q);
        sycl::free(d_dst_ref, q); sycl::free(d_dst_dpas, q);
    }

    // Test 2: Performance benchmark (realistic size)
    printf("\n=== Test 2: Performance (4096 rows x 4096 cols) ===\n");
    {
        constexpr int NROWS = 4096, NCOLS = 4096;
        std::vector<uint8_t> vx;
        std::vector<int8_t> vy_qs;
        std::vector<sycl::half2> vy_ds;
        std::vector<float> expected;
        
        generate_test_data(vx, vy_qs, vy_ds, expected, NCOLS, NROWS);
        
        int blocks_per_row = NCOLS / QK4_0;
        int vy_size = NCOLS + blocks_per_row * sizeof(sycl::half2);
        std::vector<uint8_t> vy(vy_size);
        memcpy(vy.data(), vy_qs.data(), NCOLS);
        memcpy(vy.data() + NCOLS, vy_ds.data(), blocks_per_row * sizeof(sycl::half2));
        
        auto *d_vx = sycl::malloc_device<uint8_t>(vx.size(), q);
        auto *d_vy = sycl::malloc_device<uint8_t>(vy.size(), q);
        auto *d_dst = sycl::malloc_device<float>(NROWS, q);
        
        q.memcpy(d_vx, vx.data(), vx.size());
        q.memcpy(d_vy, vy.data(), vy.size());
        q.wait();
        
        // Warmup
        ref_gemv_q4_0(q, d_vx, d_vy, d_dst, NCOLS, NROWS, 3);
        try {
            esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_dst, NCOLS, NROWS, 3);
        } catch (sycl::exception &e) {
            printf("  ESIMD DPAS FAIL: %s\n", e.what());
            sycl::free(d_vx, q); sycl::free(d_vy, q); sycl::free(d_dst, q);
            return 1;
        }
        
        // Benchmark
        printf("  Benchmark: 100 iterations each\n");
        ref_gemv_q4_0(q, d_vx, d_vy, d_dst, NCOLS, NROWS, 100);
        esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_dst, NCOLS, NROWS, 100);
        
        sycl::free(d_vx, q); sycl::free(d_vy, q); sycl::free(d_dst, q);
    }

    printf("\nDone\n");
    return 0;
}
