#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <vector>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// Test ESIMD DPAS with INT8: A(1x32) * B(32x8) = C(1x8)
// SystolicDepth=8, RepeatCount=1
// OpsPerChannel = 32/8 = 4 (max(A,B) bit size = 8, so 32/8=4)
// _K = SystolicDepth * OpsPerChannel = 8 * 4 = 32
// _M = RepeatCount = 1
// _N = ExecutionSize = deduced from B size

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int SystolicDepth = 8;
    constexpr int RepeatCount = 1;
    // For INT8: OpsPerChannel = 32/8 = 4
    // _K = 8 * 4 = 32, _M = 1
    // _N = ExecutionSize
    // B holds _K * _N elements of int8 = 32 * _N bytes
    // For _N = 8: B has 32*8 = 256 int8 values

    constexpr int _K = 32;
    constexpr int _N = 8;  // ExecutionSize for XMX8
    constexpr int _M = 1;

    // A: _M * _K = 1 * 32 = 32 int8 values
    // B: _K * _N = 32 * 8 = 256 int8 values (VNNI encoded)
    // C: _M * _N = 1 * 8 = 8 int32 values

    std::vector<int8_t> hA(32), hB(256);
    std::vector<int32_t> hC(8, 0);

    for (int i = 0; i < 32; i++) hA[i] = int8_t(i % 7 - 3);
    for (int i = 0; i < 256; i++) hB[i] = int8_t((i % 5) - 2);

    auto *dA = sycl::malloc_device<int8_t>(32, q);
    auto *dB = sycl::malloc_device<int8_t>(256, q);
    auto *dC = sycl::malloc_device<int32_t>(8, q);

    q.memcpy(dA, hA.data(), 32);
    q.memcpy(dB, hB.data(), 256);
    q.memcpy(dC, hC.data(), 32);
    q.wait();

    printf("Testing ESIMD DPAS INT8 1x32x8...\n");
    try {
        q.single_task([=]() SYCL_ESIMD_KERNEL {
            // Load A: 32 int8 values
            // ESIMD loads work with simd views
            esimd::simd<int8_t, 32> A = esimd::block_load<int8_t, 32>(dA);
            
            // Load B: 256 int8 values (VNNI format)
            esimd::simd<int8_t, 256> B = esimd::block_load<int8_t, 256>(dB);
            
            // Initialize C: 8 int32 values
            esimd::simd<int32_t, 8> C = 0;
            
            // DPAS: C += A * B
            // SystolicDepth=8, RepeatCount=1
            // Result type=int32_t, C type=int32_t, B type=int8_t, A type=int8_t
            auto result = xmx::dpas<
                SystolicDepth, RepeatCount,
                int32_t, int32_t,
                int8_t, int8_t,
                xmx::dpas_argument_type::s8,
                xmx::dpas_argument_type::s8,
                8,   // N = output elements
                256, // BN = B elements
                32   // AN = A elements
            >(C, B, A);
            
            // Store result
            esimd::block_store<int32_t>(dC, result);
        }).wait();

        q.memcpy(hC.data(), dC, 32).wait();
        
        // Verify: C[j] = sum_k A[k] * B[k*8+j]
        bool pass = true;
        for (int j = 0; j < 8; j++) {
            int32_t expected = 0;
            for (int k = 0; k < 32; k++) {
                expected += int32_t(hA[k]) * int32_t(hB[k * 8 + j]);
            }
            if (hC[j] != expected) {
                printf("FAIL C[%d]: expected %d, got %d\n", j, expected, hC[j]);
                pass = false;
            }
        }
        printf("ESIMD DPAS INT8 1x32x8: %s\n", pass ? "PASS!" : "FAIL");
    } catch (sycl::exception &e) {
        printf("ESIMD DPAS INT8 1x32x8: FAIL - %s\n", e.what());
    }

    sycl::free(dA, q); sycl::free(dB, q); sycl::free(dC, q);
    printf("Done\n");
    return 0;
}
