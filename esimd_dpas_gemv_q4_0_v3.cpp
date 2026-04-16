// ESIMD DPAS GEMV kernel for Q4_0 — OPTIMIZED VERSION
// Uses ESIMD block_load for vectorized memory access and vector ops for nibble expansion
//
// Build: icpx -fsycl -O3 esimd_dpas_gemv_q4_0_v3.cpp -o esimd_dpas_gemv_q4_0_v3

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define QK4_0 32
#define QR4_0 2
#define QK8_1 32

// DPAS tile for INT8 on XMX8 (Arc A770)
// dpas<8, 1, int32, int32, int8, int8, s8, s8>(C[8], B[256_vnni], A[32])
// A = 1x32 activation (row-major), B = 32x8 weights (VNNI), C = 1x8 partial sums
constexpr int DPAS_K = 32;
constexpr int DPAS_N = 8;  // XMX8 execution size
constexpr int DPAS_RC = 1; // RepeatCount = 1 row of activation

// Half-to-float via bit manipulation (ESIMD-compatible)
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        f = sign;  // treat denormals as zero
    } else if (exp == 31) {
        f = sign | (255u << 23) | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t i; float f; } u;
    u.i = f;
    return u.f;
}

void esimd_dpas_gemv_q4_0(
    sycl::queue &q,
    const void * vx, const void * vy, float * dst,
    int ncols, int nrows, int n_iter
) {
    const int blocks_per_row = ncols / QK4_0;
    const int nthreads = nrows / DPAS_N;
    const int qs_region = ncols / QR4_0 * nrows;
    const int d_region = qs_region;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    int tid = id[0];
                    int row_base = tid * DPAS_N;

                    const uint8_t *qs = (const uint8_t*)vx;
                    const uint16_t *db = (const uint16_t*)((const uint8_t*)vx + d_region);
                    const int8_t *aqs = (const int8_t*)vy;
                    const uint32_t *ads = (const uint32_t*)((const char*)vy + ncols);

                    float row_acc[DPAS_N] = {0.0f};

                    for (int b = 0; b < blocks_per_row; b++) {
                        // Load activation: 32 int8 values using block_load
                        // Alignment: aqs may not be 128-byte aligned per block,
                        // so use scalar load into simd register
                        esimd::simd<int8_t, 32> A;
                        A.copy_from(aqs + b * QK8_1);

                        // Load activation d and sum
                        uint32_t ds = ads[b];
                        float d_a = f16_to_f32(ds & 0xFFFF);
                        float sum_a = f16_to_f32(ds >> 16);

                        // Build B matrix: 8 weight rows × 32 K-elements in VNNI
                        // = 256 int8 values
                        esimd::simd<int8_t, 256> B = 0;

                        // Process all 8 weight rows
                        #pragma unroll
                        for (int row = 0; row < DPAS_N; row++) {
                            int r = row_base + row;
                            // Load 16 bytes of Q4_0 nibbles using block_load
                            const uint8_t *nib_ptr = qs + (r * blocks_per_row + b) * 16;
                            esimd::simd<uint8_t, 16> nibbles;
                            nibbles.copy_from(nib_ptr);

                            // Expand nibbles to signed int8 and VNNI-pack
                            // 16 bytes → 32 nibbles → 32 int8 (dequant: -8)
                            // VNNI: B[k][n] at (k/4)*N*4 + n*4 + (k%4)
                            // k = 0..31, n = row (0..7)
                            #pragma unroll
                            for (int j = 0; j < 16; j++) {
                                uint8_t byte = nibbles[j];
                                int8_t lo = (int8_t)(byte & 0x0F) - 8;
                                int8_t hi = (int8_t)((byte >> 4) & 0x0F) - 8;

                                // k = j*2: lo nibble → VNNI group j/2
                                // k = j*2+1: hi nibble → VNNI group j/2
                                int k0 = j * 2;
                                int vnni_group = k0 / 4;
                                int vnni_offset = k0 % 4;
                                B[vnni_group * DPAS_N * 4 + row * 4 + vnni_offset] = lo;

                                int k1 = j * 2 + 1;
                                vnni_group = k1 / 4;
                                vnni_offset = k1 % 4;
                                B[vnni_group * DPAS_N * 4 + row * 4 + vnni_offset] = hi;
                            }

                            // Load weight scale
                            uint16_t d_bits = db[r * blocks_per_row + b];
                            float d_w = f16_to_f32(d_bits);
                        }

                        // DPAS: C[8] += A[32] * B[256_vnni]
                        esimd::simd<int32_t, 8> C = 0;
                        C = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t,
                                      xmx::dpas_argument_type::s8,
                                      xmx::dpas_argument_type::s8,
                                      8, 256, 32>(C, B, A);

                        // Scale and accumulate
                        #pragma unroll
                        for (int row = 0; row < DPAS_N; row++) {
                            uint16_t d_bits = db[(row_base + row) * blocks_per_row + b];
                            float d_w = f16_to_f32(d_bits);
                            row_acc[row] += d_w * ((float)C[row] * d_a - 8.0f * sum_a);
                        }
                    }

                    // Store results
                    esimd::simd<float, DPAS_N> out;
                    #pragma unroll
                    for (int i = 0; i < DPAS_N; i++) out[i] = row_acc[i];
                    out.copy_to(dst + row_base);
                }
            );
        }).wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter;
    printf("  ESIMD DPAS: %.3f ms/iter, %.1f GB/s\n", ms,
           (double)(nrows * ncols * 2 / 2 + ncols * 34) / (ms * 1e6));
}

void ref_gemv_q4_0(sycl::queue &q, const void * vx, const void * vy, float * dst,
                   int ncols, int nrows, int n_iter) {
    const int blocks_per_row = ncols / QK4_0;
    const int qs_region = ncols / QR4_0 * nrows;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(nrows), [=](sycl::id<1> idx) {
                int r = idx[0];
                const uint8_t *qs = (const uint8_t*)vx;
                const uint16_t *db = (const uint16_t*)((const uint8_t*)vx + qs_region);
                const int8_t *aqs = (const int8_t*)vy;
                const uint32_t *ads = (const uint32_t*)((const char*)vy + ncols);

                float sum = 0.0f;
                for (int b = 0; b < blocks_per_row; b++) {
                    const uint8_t *nib = qs + (r * blocks_per_row + b) * 16;
                    float d_w = f16_to_f32(db[r * blocks_per_row + b]);
                    uint32_t ds = ads[b];
                    float d_a = f16_to_f32(ds & 0xFFFF);
                    float sum_a = f16_to_f32(ds >> 16);

                    int32_t isum = 0;
                    for (int j = 0; j < 16; j++) {
                        int8_t lo = (int8_t)(nib[j] & 0x0F) - 8;
                        int8_t hi = (int8_t)((nib[j] >> 4) & 0x0F) - 8;
                        isum += (int32_t)lo * (int32_t)aqs[b * 32 + j * 2];
                        isum += (int32_t)hi * (int32_t)aqs[b * 32 + j * 2 + 1];
                    }
                    sum += d_w * ((float)isum * d_a - 8.0f * sum_a);
                }
                dst[r] = sum;
            });
        }).wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter;
    printf("  Reference:  %.3f ms/iter, %.1f GB/s\n", ms,
           (double)(nrows * ncols * 2 / 2 + ncols * 34) / (ms * 1e6));
}

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    auto test = [&](int nrows, int ncols) {
        printf("\n=== %d rows x %d cols ===\n", nrows, ncols);
        int bpr = ncols / QK4_0;
        int qs_sz = ncols / 2 * nrows;
        int vx_sz = qs_sz + nrows * bpr * 2;
        int vy_sz = ncols + bpr * 4;

        std::vector<uint8_t> vx(vx_sz), vy(vy_sz);
        std::vector<float> h_ref(nrows), h_dpas(nrows);

        // Fill with test data
        for (int i = 0; i < vx_sz; i++) vx[i] = (uint8_t)(i * 7 + 13);
        for (int i = 0; i < ncols; i++) ((int8_t*)vy.data())[i] = (int8_t)(i % 11 - 5);
        for (int b = 0; b < bpr; b++) {
            float d = 1.0f, s = 0.0f;
            for (int k = 0; k < 32; k++) s += (float)((int8_t*)vy.data())[b * 32 + k];
            // Store as half2
            // Store as two half values
            sycl::half d_h(d), s_h(s);
            uint32_t ds_bits = 0;
            memcpy(&ds_bits, &d_h, 2);
            memcpy(((char*)&ds_bits)+2, &s_h, 2);
            *(uint32_t*)(vy.data() + ncols + b * 4) = ds_bits;
        }
        // Fill d region with 1.0f half values
        for (int r = 0; r < nrows; r++)
            for (int b = 0; b < bpr; b++) {
                sycl::half one(1.0f);
                memcpy(vx.data() + qs_sz + (r * bpr + b) * 2, &one, 2);
            }

        auto *d_vx = sycl::malloc_device<uint8_t>(vx_sz, q);
        auto *d_vy = sycl::malloc_device<uint8_t>(vy_sz, q);
        auto *d_r1 = sycl::malloc_device<float>(nrows, q);
        auto *d_r2 = sycl::malloc_device<float>(nrows, q);
        q.memcpy(d_vx, vx.data(), vx_sz);
        q.memcpy(d_vy, vy.data(), vy_sz);
        q.wait();

        // Warmup + correctness
        ref_gemv_q4_0(q, d_vx, d_vy, d_r1, ncols, nrows, 3);
        try {
            esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_r2, ncols, nrows, 3);
        } catch (sycl::exception &e) {
            printf("  ESIMD DPAS FAIL: %s\n", e.what());
            sycl::free(d_vx, q); sycl::free(d_vy, q);
            sycl::free(d_r1, q); sycl::free(d_r2, q);
            return;
        }

        q.memcpy(h_ref.data(), d_r1, nrows * sizeof(float));
        q.memcpy(h_dpas.data(), d_r2, nrows * sizeof(float));
        q.wait();

        float max_err = 0;
        for (int i = 0; i < nrows; i++) max_err = std::max(max_err, fabsf(h_ref[i] - h_dpas[i]));
        printf("  Correctness: max_err = %.6f %s\n", max_err, max_err < 0.01 ? "PASS" : "FAIL");

        // Benchmark
        printf("  Benchmark (100 iters):\n");
        ref_gemv_q4_0(q, d_vx, d_vy, d_r1, ncols, nrows, 100);
        esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_r2, ncols, nrows, 100);

        sycl::free(d_vx, q); sycl::free(d_vy, q);
        sycl::free(d_r1, q); sycl::free(d_r2, q);
    };

    test(256, 512);
    test(4096, 4096);
    // Qwen3.5-9B layer: ~4608 x 4096
    test(4608, 4096);

    printf("\nDone\n");
    return 0;
}
