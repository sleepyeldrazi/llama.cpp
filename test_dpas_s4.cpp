// ESIMD DPAS s4×s8 test — 4-bit weights × 8-bit activations
// Correct VNNI packing: 8 4-bit values per 32-bit word, 4 groups × 8 cols = 32 words
//
// Build: icpx -fsycl -O3 test_dpas_s4.cpp -o test_dpas_s4

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <cstring>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // s4 × s8 DPAS: SystolicDepth=8, RepeatCount=1, ExecSize=8
    // OpsPerChannel = 32/max(4,8) = 4
    // _K = SD*OPC = 8*4 = 32
    // A: 1×32 = 32 int8 (s8, row-major, horizontal packing)
    // B: 32×8 in VNNI for s4: 32 int32 words = 128 bytes
    //    Word[kgroup*8+col] = pack of 8 4-bit values at bit offsets (kinner*4)
    //    kgroup = k/8, kinner = k%8, col = n
    // C: 1×8 = 8 int32

    constexpr int K = 32, N = 8, KGROUPS = 4;

    // Generate test data
    int8_t hA[K];
    int8_t weight[K * N];  // Reference weight values (signed, -8..7 range)
    int32_t expected[N];

    for (int i = 0; i < K; i++) hA[i] = (int8_t)(i % 7 - 3);

    // Generate 4-bit signed weights (-8..7)
    // These map to unsigned nibbles: signed_val & 0xF
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            weight[k * N + n] = (int8_t)((k + n) % 15 - 7);
        }
    }

    // Expected: C[n] = sum_k A[k] * weight[k][n]
    for (int n = 0; n < N; n++) {
        expected[n] = 0;
        for (int k = 0; k < K; k++)
            expected[n] += (int32_t)hA[k] * (int32_t)weight[k * N + n];
    }

    // VNNI pack B: 32 int32 words
    uint32_t hB_vnni[KGROUPS * N];  // 32 words
    memset(hB_vnni, 0, sizeof(hB_vnni));

    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            int kgroup = k / 8;
            int kinner = k % 8;
            int bit_offset = kinner * 4;
            // Store signed 4-bit value (mask to 4 bits)
            uint32_t val = (uint32_t)(weight[k * N + n] & 0xF);
            hB_vnni[kgroup * N + n] |= (val << bit_offset);
        }
    }

    // Upload
    auto *dA = sycl::malloc_device<int8_t>(K, q);
    auto *dB = sycl::malloc_device<uint32_t>(KGROUPS * N, q);
    auto *dC = sycl::malloc_device<int32_t>(N, q);

    q.memcpy(dA, hA, K);
    q.memcpy(dB, hB_vnni, KGROUPS * N * 4);
    q.memset(dC, 0, N * 4);
    q.wait();

    printf("Testing s4×s8 DPAS (correct VNNI)...\n");
    try {
        q.single_task([=]() SYCL_ESIMD_KERNEL {
            esimd::simd<int8_t, 32> A;
            A.copy_from(dA);

            // B: 128 bytes = 32 int32 words
            // Load as int8_t[128]
            esimd::simd<int8_t, 128> B;
            B.copy_from((const int8_t*)dB);

            esimd::simd<int32_t, 8> C = 0;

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
