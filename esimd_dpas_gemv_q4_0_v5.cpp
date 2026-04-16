// ESIMD DPAS GEMV kernel for Q4_0 — V5: Direct 4-bit DPAS
// Uses dpas_argument_type::s4 to avoid nibble expansion entirely
// Q4_0 nibbles are stored as unsigned 0..15, but s4 would interpret as signed -8..7
// The DPAS hardware can do 4-bit signed multiply!
//
// With s4×s8 DPAS on XMX8:
// OpsPerChannel = 32/max(4,8) = 4
// K = SystolicDepth * OpsPerChannel = 8 * 4 = 32
// So we can process 32 K-elements per DPAS call with 4-bit weights!
// But wait: 4-bit values packed into bytes means 16 bytes = 32 nibbles = 32 K-elements
// That's EXACTLY one Q4_0 block!
//
// For s4 type: A simd element packs multiple 4-bit values into larger integers
// We need to understand how s4 packing works in ESIMD DPAS
//
// Build: icpx -fsycl -O3 esimd_dpas_gemv_q4_0_v5.cpp -o esimd_dpas_gemv_q4_0_v5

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

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // Test: s4 × s8 DPAS
    // With s4 (4-bit signed) and s8 (8-bit signed):
    // OpsPerChannel = 32 / max(4, 8) = 4
    // K = SystolicDepth * OpsPerChannel = 8 * 4 = 32
    // With RC=1: A is 1x32 = 32 elements, but each element is 4-bit packed
    // So A needs 32 * 4 / 8 = 16 bytes of data
    // B needs K * N * 8 / 8 = 32 * 8 = 256 bytes
    // C is 1 * 8 = 8 int32
    
    printf("\nTest 1: s4 × s8 DPAS (4-bit signed weights × 8-bit signed activations)\n");
    
    // Create test data
    // A = activation: 32 int8 values (s8, row-major)
    // B = weights: 32 K-elements × 8 columns, each 4-bit signed, VNNI packed
    // For s4 with OpsPerChannel=4: VNNI packs 4×4-bit values into 16-bit words
    // So 32 K-elements / 4 = 8 groups, 8 columns → 8*8 = 64 16-bit words = 128 bytes
    
    // Actually, for s4 B-matrix in VNNI format:
    // Each 16-bit word holds 4 4-bit values vertically (same column, consecutive K)
    // Number of VNNI groups in K: 32/4 = 8
    // Number of columns N: 8
    // Total 16-bit words: 8 * 8 = 64 → 128 bytes
    // But DPAS wants the data as a simd of the "natural type"
    // For s4: natural type is int8_t (packed pairs of 4-bit values)
    // Or maybe it uses int16_t for VNNI-packed groups of 4 values
    
    // Let me check: for s4, the B operand natural type from dpas_common.hpp
    // DpasNaturalOperandType<s4>::type = signed char (int8_t)
    // But s4 has 4 bits per element, so 2 elements per byte
    // And VNNI packing: 4 consecutive K values per column packed into 16 bits (4×4=16)
    
    // Let me just try it with int8_t and see what happens
    
    // Simpler test first: 1 row of weights (8 columns of s4)
    // A[1×32] s8, B[32×8] s4 VNNI, C[1×8] int32
    
    constexpr int K = 32, N = 8;
    
    // Activation: 32 int8 values
    int8_t hA[K];
    for (int i = 0; i < K; i++) hA[i] = (int8_t)(i % 7 - 3);
    
    // Weights: 32 K × 8 N, s4 values (-8..7), VNNI packed
    // For s4 VNNI: 4 consecutive K-values per column packed into 16-bit word
    // Layout: word[kgroup * N + col] = val[k*4+3]<<12 | val[k*4+2]<<8 | val[k*4+1]<<4 | val[k*4+0]
    // Where kgroup = k/4, col = column index, val[i] is 4-bit signed (stored as unsigned 0..15, representing -8..7)
    // BUT: s4 values are 4-bit signed. Value 0xF = -1, 0x0 = 0, etc.
    // Q4_0 nibbles are unsigned 0..15 representing 0..15 (NOT signed)
    // We'd need to convert: Q4_0 nibble v → signed s4 value (v - 8)
    // But that requires expansion...
    // 
    // Actually, the DPAS hardware for s4 will interpret the 4-bit values as signed
    // So if we pass Q4_0 nibbles directly, they'll be interpreted as:
    // 0→0, 1→1, ..., 7→7, 8→-8, 9→-7, ..., 15→-1
    // But Q4_0 needs: 0→-8, 1→-7, ..., 7→-1, 8→0, ..., 15→7
    // That's a different mapping! We'd need to XOR with 0x8 to convert.
    //
    // Hmm, this is getting complicated. Let me just test if s4 DPAS works at all.

    // VNNI-packed B for s4: 8 K-groups × 8 columns = 64 uint16_t values
    uint16_t hB_vnni[K/4 * N];  // 64 values
    int8_t weight_vals[K * N];   // reference weights
    
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            // Generate signed 4-bit values (-8..7)
            int8_t val = (int8_t)((k + n) % 15 - 7);
            val = val & 0x0F; // mask to 4 bits (signed representation)
            weight_vals[k * N + n] = (int8_t)((val << 4) >> 4); // sign extend
            
            // VNNI pack: kgroup, col, kinner
            int kgroup = k / 4;
            int kinner = k % 4;
            uint16_t &word = hB_vnni[kgroup * N + n];
            word &= ~(0xF << (kinner * 4));  // clear
            word |= ((uint16_t)(val & 0xF)) << (kinner * 4);
        }
    }
    
    // Expected: C[n] = sum_k A[k] * weight[k][n]
    int32_t expected[N];
    for (int n = 0; n < N; n++) {
        expected[n] = 0;
        for (int k = 0; k < K; k++)
            expected[n] += (int32_t)hA[k] * (int32_t)weight_vals[k * N + n];
    }
    
    auto *dA = sycl::malloc_device<int8_t>(K, q);
    auto *dB = sycl::malloc_device<uint16_t>(K/4 * N, q);
    auto *dC = sycl::malloc_device<int32_t>(N, q);
    
    q.memcpy(dA, hA, K);
    q.memcpy(dB, hB_vnni, K/4 * N * 2);
    q.wait();
    
    printf("Testing s4×s8 DPAS...\n");
    try {
        q.single_task([=]() SYCL_ESIMD_KERNEL {
            // Load A: 32 int8 values
            esimd::simd<int8_t, 32> A;
            A.copy_from(dA);
            
            // Load B: 64 uint16_t = 128 bytes of VNNI-packed s4 data
            esimd::simd<uint16_t, 64> B_raw;
            B_raw.copy_from(dB);
            
            // Cast to int8_t for DPAS (since s4 natural type is int8_t)
            // 64 uint16_t = 128 int8_t
            esimd::simd<int8_t, 128> B;
            B = B_raw.bit_cast_view<int8_t>();
            
            esimd::simd<int32_t, 8> C = 0;
            
            // dpas<8, 1, int32, int32, int8(s4 packed), int8(s8), s4, s8, 8, 128, 32>
            C = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t,
                          xmx::dpas_argument_type::s4,
                          xmx::dpas_argument_type::s8,
                          8, 128, 32>(C, B, A);
            
            C.copy_to(dC);
        }).wait();
        
        int32_t hC[N];
        q.memcpy(hC, dC, N * 4).wait();
        
        bool pass = true;
        for (int n = 0; n < N; n++) {
            printf("  C[%d]: expected %d, got %d\n", n, expected[n], hC[n]);
            if (hC[n] != expected[n]) pass = false;
        }
        printf("s4×s8 DPAS: %s\n", pass ? "PASS!" : "FAIL");
    } catch (sycl::exception &e) {
        printf("s4×s8 DPAS FAIL: %s\n", e.what());
    }
    
    sycl::free(dA, q); sycl::free(dB, q); sycl::free(dC, q);
    
    printf("\nDone\n");
    return 0;
}
