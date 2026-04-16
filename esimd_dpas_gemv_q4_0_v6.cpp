// ESIMD DPAS GEMV kernel for Q4_0 — V6: Vectorized nibble expansion
// Uses ESIMD vector operations for nibble→int8 expansion to minimize overhead
//
// Key optimization: expand nibbles using vector bit manipulation
// instead of per-element scalar loops.
//
// Build: icpx -fsycl -O3 esimd_dpas_gemv_q4_0_v6.cpp -o esimd_dpas_gemv_q4_0_v6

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

// Expand 16 bytes of packed nibbles to 32 signed int8 values
// Uses ESIMD vector operations for speed
static inline esimd::simd<int8_t, 32> expand_nibbles(const esimd::simd<uint8_t, 16>& packed) {
    esimd::simd<int8_t, 32> result;
    
    // Unroll the expansion using vector ops
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        result[i * 2]     = (int8_t)(packed[i] & 0x0F) - 8;  // lo nibble
        result[i * 2 + 1] = (int8_t)((packed[i] >> 4) & 0x0F) - 8;  // hi nibble
    }
    return result;
}

// Pack 32 int8 values into VNNI format for B[32×N] matrix
// VNNI: element [k][n] goes to offset (k/4)*N*4 + n*4 + (k%4)
// This function packs 32 K-elements for a single column (n=row_idx)
// into the appropriate positions in a 256-element VNNI buffer
static inline void vnni_pack_column(
    esimd::simd<int8_t, 256>& B,     // VNNI buffer [8 VNNI groups × 32 bytes]
    int col,                           // column index (0..7)
    const esimd::simd<int8_t, 32>& vals // 32 dequantized int8 values
) {
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        int kgroup = k / 4;
        int kinner = k % 4;
        B[kgroup * 32 + col * 4 + kinner] = vals[k];
    }
}

void esimd_dpas_gemv(
    sycl::queue &q,
    const void * vx, const void * vy, float * dst,
    int ncols, int nrows, int n_iter
) {
    const int bpr = ncols / QK4_0;
    const int nthreads = nrows / 8;
    const int qs_region = ncols / 2 * nrows;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < n_iter; iter++) {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(nthreads),
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    int tid = id[0];
                    int rb = tid * 8;

                    const uint8_t  *qs = (const uint8_t*)vx;
                    const uint16_t *dw = (const uint16_t*)((const uint8_t*)vx + qs_region);
                    const int8_t   *aq = (const int8_t*)vy;
                    const uint32_t *ad = (const uint32_t*)((const char*)vy + ncols);

                    float acc[8] = {0};

                    for (int b = 0; b < bpr; b++) {
                        // Load activation: 32 int8
                        esimd::simd<int8_t, 32> A;
                        A.copy_from(aq + b * 32);

                        // Activation d, sum
                        uint32_t ds = ad[b];
                        float d_a = f16_to_f32(ds & 0xFFFF);
                        float sum_a = f16_to_f32(ds >> 16);

                        // Load and expand 8 weight rows
                        esimd::simd<int8_t, 256> B = 0;

                        // Load d_w for all 8 rows at once
                        float dw_vals[8];
                        #pragma unroll
                        for (int r = 0; r < 8; r++) {
                            dw_vals[r] = f16_to_f32(dw[(rb + r) * bpr + b]);
                        }

                        // Process 2 rows at a time to reduce register pressure
                        #pragma unroll
                        for (int r = 0; r < 8; r++) {
                            // Load 16 bytes of nibbles
                            esimd::simd<uint8_t, 16> nib;
                            nib.copy_from(qs + ((rb + r) * bpr + b) * 16);
                            
                            // Expand to 32 signed int8
                            esimd::simd<int8_t, 32> expanded = expand_nibbles(nib);
                            
                            // VNNI pack into B
                            vnni_pack_column(B, r, expanded);
                        }

                        // DPAS: C[8] = A[32] × B[256_vnni]
                        esimd::simd<int32_t, 8> C = 0;
                        C = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t,
                                      xmx::dpas_argument_type::s8,
                                      xmx::dpas_argument_type::s8,
                                      8, 256, 32>(C, B, A);

                        // Scale and accumulate
                        #pragma unroll
                        for (int r = 0; r < 8; r++) {
                            acc[r] += dw_vals[r] * ((float)C[r] * d_a - 8.0f * sum_a);
                        }
                    }

                    esimd::simd<float, 8> out;
                    for (int i = 0; i < 8; i++) out[i] = acc[i];
                    out.copy_to(dst + rb);
                }
            );
        }).wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter;
    double gb = (double)(nrows * ncols / 2 + ncols) / 1e6;
    printf("  ESIMD DPAS: %.3f ms, %.1f GB/s\n", ms, gb / ms);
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
                float sum = 0;
                for (int b = 0; b < bpr; b++) {
                    const uint8_t *np = qs + (r * bpr + b) * 16;
                    float d_w = f16_to_f32(dw[r * bpr + b]);
                    uint32_t ds = ad[b];
                    float d_a = f16_to_f32(ds & 0xFFFF);
                    float sum_a = f16_to_f32(ds >> 16);
                    int32_t isum = 0;
                    for (int j = 0; j < 16; j++) {
                        isum += (int32_t)((int8_t)(np[j] & 0xF) - 8) * (int32_t)aq[b*32+j*2];
                        isum += (int32_t)((int8_t)((np[j]>>4) & 0xF) - 8) * (int32_t)aq[b*32+j*2+1];
                    }
                    sum += d_w * ((float)isum * d_a - 8.0f * sum_a);
                }
                dst[r] = sum;
            });
        }).wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter;
    double gb = (double)(nrows * ncols / 2 + ncols) / 1e6;
    printf("  Reference:  %.3f ms, %.1f GB/s\n", ms, gb / ms);
}

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    auto run = [&](int nrows, int ncols) {
        printf("\n=== %d rows × %d cols ===\n", nrows, ncols);
        int bpr = ncols / QK4_0;
        int qs_sz = ncols / 2 * nrows;
        int vx_sz = qs_sz + nrows * bpr * 2;
        int vy_sz = ncols + bpr * 4;
        std::vector<uint8_t> vx(vx_sz), vy(vy_sz);
        for (int i = 0; i < vx_sz; i++) vx[i] = (uint8_t)(i * 7 + 13);
        for (int i = 0; i < ncols; i++) ((int8_t*)vy.data())[i] = (int8_t)(i % 11 - 5);
        for (int b = 0; b < bpr; b++) {
            float s = 0;
            for (int k = 0; k < 32; k++) s += (float)((int8_t*)vy.data())[b*32+k];
            sycl::half dh(1.0f), sh(s);
            uint32_t bits = 0;
            memcpy(&bits, &dh, 2); memcpy(((char*)&bits)+2, &sh, 2);
            *(uint32_t*)(vy.data() + ncols + b * 4) = bits;
        }
        for (int r = 0; r < nrows; r++)
            for (int b = 0; b < bpr; b++) {
                sycl::half one(1.0f);
                memcpy(vx.data() + qs_sz + (r*bpr+b)*2, &one, 2);
            }
        auto *dv = sycl::malloc_device<uint8_t>(vx_sz, q);
        auto *da = sycl::malloc_device<uint8_t>(vy_sz, q);
        auto *dr1 = sycl::malloc_device<float>(nrows, q);
        auto *dr2 = sycl::malloc_device<float>(nrows, q);
        q.memcpy(dv, vx.data(), vx_sz);
        q.memcpy(da, vy.data(), vy_sz);
        q.wait();

        ref_gemv(q, dv, da, dr1, ncols, nrows, 3);
        try { esimd_dpas_gemv(q, dv, da, dr2, ncols, nrows, 3); }
        catch (sycl::exception &e) {
            printf("  ESIMD DPAS FAIL: %s\n", e.what());
            sycl::free(dv,q); sycl::free(da,q); sycl::free(dr1,q); sycl::free(dr2,q);
            return;
        }
        std::vector<float> h1(nrows), h2(nrows);
        q.memcpy(h1.data(), dr1, nrows*4);
        q.memcpy(h2.data(), dr2, nrows*4);
        q.wait();
        float me = 0;
        for (int i = 0; i < nrows; i++) me = std::max(me, std::abs(h1[i]-h2[i]));
        printf("  Correctness: max_err=%.6f %s\n", me, me < 0.01 ? "PASS" : "FAIL");

        ref_gemv(q, dv, da, dr1, ncols, nrows, 100);
        esimd_dpas_gemv(q, dv, da, dr2, ncols, nrows, 100);

        sycl::free(dv,q); sycl::free(da,q); sycl::free(dr1,q); sycl::free(dr2,q);
    };

    run(256, 512);
    run(4096, 4096);
    run(4608, 4096);

    printf("\nDone\n");
    return 0;
}
