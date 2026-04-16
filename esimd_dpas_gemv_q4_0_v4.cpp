// ESIMD DPAS GEMV kernel for Q4_0 — V4: Batched DPAS with minimal overhead
// Key insight: Process 4 blocks per DPAS batch, accumulate in int32, scale afterward
//
// Strategy:
// - Load multiple activation blocks and weight rows in batch
// - Use DPAS for the heavy multiply-accumulate
// - Minimize register setup overhead by vectorizing nibble expansion
//
// Build: icpx -fsycl -O3 esimd_dpas_gemv_q4_0_v4.cpp -o esimd_dpas_gemv_q4_0_v4

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define QK4_0 32
#define QR4_0 2
#define QK8_1 32

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) { f = sign; }
    else if (exp == 31) { f = sign | (255u << 23) | (mant << 13); }
    else { f = sign | ((exp + 112u) << 23) | (mant << 13); }
    union { uint32_t i; float f; } u; u.i = f; return u.f;
}

// For GEMV, we have 1 activation vector and many weight rows.
// DPAS requires N=8 output columns. We repurpose these as 8 weight rows.
// A = activation[1×32], B = weights[32×8] in VNNI, C = result[1×8]
//
// Key optimization: Use RepeatCount=8 to process 8 activation "rows"
// But we only have 1 activation row! Instead:
// Use dpas<8, 1> which gives C[1×8] from A[1×32] × B[32×8]
// This processes 8 weight rows per DPAS call.
//
// For memory efficiency, we should batch DPAS calls for multiple K-blocks.
// But scales vary per block, so we can't cross-block accumulate in int32.
// Unless: we separate the accumulation into:
//   1) sum = Σ_d_w * (dpas_result * d_a - 8 * sum_a)
// and compute per-block, reading back DPAS result each time.
//
// The bottleneck is nibble expansion. Let's try to make that faster
// by using ESIMD vector operations.

void esimd_dpas_gemv_q4_0(
    sycl::queue &q,
    const void * vx, const void * vy, float * dst,
    int ncols, int nrows, int n_iter
) {
    const int bpr = ncols / QK4_0;     // blocks per row
    const int nthreads = nrows / 8;    // 8 weight rows per ESIMD thread
    const int qs_region = ncols / 2 * nrows;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    int tid = id[0];
                    int rb = tid * 8;  // row base

                    const uint8_t  *qs = (const uint8_t*)vx;
                    const uint16_t *dw = (const uint16_t*)((const uint8_t*)vx + qs_region);
                    const int8_t   *aq = (const int8_t*)vy;
                    const uint32_t *ad = (const uint32_t*)((const char*)vy + ncols);

                    // Per-row float accumulators
                    float acc[8] = {0};

                    for (int b = 0; b < bpr; b++) {
                        // --- Activation: load 32 int8 as A[1×32] ---
                        esimd::simd<int8_t, 32> A;
                        A.copy_from(aq + b * 32);

                        // Activation d, sum
                        uint32_t ds = ad[b];
                        float d_a = f16_to_f32(ds & 0xFFFF);
                        float sum_a = f16_to_f32(ds >> 16);

                        // --- Weights: build VNNI-packed B[32×8] ---
                        // 8 rows × 32 K-elements = 256 int8
                        // VNNI layout: groups of 4 K-values per column
                        // B_vnni[kgroup][col][kinner] at offset kgroup*32 + col*4 + kinner
                        // where kgroup = k/4, col = row(0..7), kinner = k%4

                        esimd::simd<int8_t, 256> B = 0;

                        #pragma unroll
                        for (int r = 0; r < 8; r++) {
                            // Load 16 bytes of packed nibbles
                            const uint8_t *np = qs + ((rb + r) * bpr + b) * 16;
                            esimd::simd<uint8_t, 16> nib;
                            nib.copy_from(np);

                            // Expand 16 bytes → 32 nibbles → 32 signed int8
                            // Pack into VNNI: k/4 groups of 4 values
                            // Each byte: low nibble at k=2*j, high at k=2*j+1
                            // VNNI groups: k/4, so pairs (2j, 2j+1) may span groups
                            // Byte j: lo→k=2j, hi→k=2j+1
                            // k=2j: group=2j/4=j/2, offset=2j%4=(2*(j%2))
                            // k=2j+1: group=(2j+1)/4, offset=(2j+1)%4

                            #pragma unroll
                            for (int j = 0; j < 16; j++) {
                                uint8_t byte_val = nib[j];
                                int8_t lo = (int8_t)(byte_val & 0x0F) - 8;
                                int8_t hi = (int8_t)((byte_val >> 4) & 0x0F) - 8;

                                int k0 = 2 * j;
                                int g0 = k0 / 4;
                                int o0 = k0 % 4;
                                B[g0 * 32 + r * 4 + o0] = lo;

                                int k1 = 2 * j + 1;
                                int g1 = k1 / 4;
                                int o1 = k1 % 4;
                                B[g1 * 32 + r * 4 + o1] = hi;
                            }
                        }

                        // DPAS: C[8] = A[32] × B[256_vnni]
                        esimd::simd<int32_t, 8> C = 0;
                        C = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t,
                                      xmx::dpas_argument_type::s8,
                                      xmx::dpas_argument_type::s8,
                                      8, 256, 32>(C, B, A);

                        // Scale: result[r] += d_w * (C[r] * d_a - 8 * sum_a)
                        #pragma unroll
                        for (int r = 0; r < 8; r++) {
                            float dw_r = f16_to_f32(dw[(rb + r) * bpr + b]);
                            acc[r] += dw_r * ((float)C[r] * d_a - 8.0f * sum_a);
                        }
                    }

                    // Store
                    esimd::simd<float, 8> out;
                    for (int i = 0; i < 8; i++) out[i] = acc[i];
                    out.copy_to(dst + rb);
                }
            );
        }).wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter;
    double data_gb = (double)(nrows * ncols / 2 + ncols) / 1e6; // Q4_0 + Q8_1 bytes
    printf("  ESIMD DPAS: %.3f ms, %.1f GB/s\n", ms, data_gb / ms);
}

void ref_gemv(sycl::queue &q, const void * vx, const void * vy, float * dst,
              int ncols, int nrows, int n_iter) {
    const int bpr = ncols / QK4_0;
    const int qs_region = ncols / 2 * nrows;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(nrows), [=](sycl::id<1> idx) {
                int r = idx[0];
                const uint8_t *qs = (const uint8_t*)vx;
                const uint16_t *dw = (const uint16_t*)((const uint8_t*)vx + qs_region);
                const int8_t *aq = (const int8_t*)vy;
                const uint32_t *ad = (const uint32_t*)((const char*)vy + ncols);

                float sum = 0.0f;
                for (int b = 0; b < bpr; b++) {
                    const uint8_t *np = qs + (r * bpr + b) * 16;
                    float dw_r = f16_to_f32(dw[r * bpr + b]);
                    uint32_t ds = ad[b];
                    float d_a = f16_to_f32(ds & 0xFFFF);
                    float sum_a = f16_to_f32(ds >> 16);
                    int32_t isum = 0;
                    for (int j = 0; j < 16; j++) {
                        isum += (int32_t)((int8_t)(np[j] & 0xF) - 8) * (int32_t)aq[b * 32 + j * 2];
                        isum += (int32_t)((int8_t)((np[j] >> 4) & 0xF) - 8) * (int32_t)aq[b * 32 + j * 2 + 1];
                    }
                    sum += dw_r * ((float)isum * d_a - 8.0f * sum_a);
                }
                dst[r] = sum;
            });
        }).wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter;
    double data_gb = (double)(nrows * ncols / 2 + ncols) / 1e6;
    printf("  Reference:  %.3f ms, %.1f GB/s\n", ms, data_gb / ms);
}

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    auto run_test = [&](int nrows, int ncols) {
        printf("\n=== %d rows × %d cols (%d blocks/row) ===\n", nrows, ncols, ncols / QK4_0);
        int bpr = ncols / QK4_0;
        int qs_sz = ncols / 2 * nrows;
        int vx_sz = qs_sz + nrows * bpr * 2;
        int vy_sz = ncols + bpr * 4;

        std::vector<uint8_t> vx(vx_sz), vy(vy_sz);
        for (int i = 0; i < vx_sz; i++) vx[i] = (uint8_t)(i * 7 + 13);
        for (int i = 0; i < ncols; i++) ((int8_t*)vy.data())[i] = (int8_t)(i % 11 - 5);
        for (int b = 0; b < bpr; b++) {
            float s = 0;
            for (int k = 0; k < 32; k++) s += (float)((int8_t*)vy.data())[b * 32 + k];
            sycl::half dh(1.0f), sh(s);
            uint32_t bits = 0;
            memcpy(&bits, &dh, 2);
            memcpy(((char*)&bits)+2, &sh, 2);
            *(uint32_t*)(vy.data() + ncols + b * 4) = bits;
        }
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

        ref_gemv(q, d_vx, d_vy, d_r1, ncols, nrows, 3);
        try {
            esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_r2, ncols, nrows, 3);
        } catch (sycl::exception &e) {
            printf("  ESIMD DPAS FAIL: %s\n", e.what());
            sycl::free(d_vx, q); sycl::free(d_vy, q);
            sycl::free(d_r1, q); sycl::free(d_r2, q);
            return;
        }

        std::vector<float> h1(nrows), h2(nrows);
        q.memcpy(h1.data(), d_r1, nrows * 4);
        q.memcpy(h2.data(), d_r2, nrows * 4);
        q.wait();

        float me = 0;
        for (int i = 0; i < nrows; i++) me = std::max(me, std::abs(h1[i] - h2[i]));
        printf("  Correctness: max_err=%.6f %s\n", me, me < 0.01 ? "PASS" : "FAIL");

        ref_gemv(q, d_vx, d_vy, d_r1, ncols, nrows, 100);
        esimd_dpas_gemv_q4_0(q, d_vx, d_vy, d_r2, ncols, nrows, 100);

        sycl::free(d_vx, q); sycl::free(d_vy, q);
        sycl::free(d_r1, q); sycl::free(d_r2, q);
    };

    run_test(256, 512);
    run_test(4096, 4096);
    run_test(4608, 4096);

    printf("\nDone\n");
    return 0;
}
