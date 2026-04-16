#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <vector>
#include <cstdint>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx  = sycl::ext::intel::esimd::xmx;

constexpr int K = 32;
constexpr int N = 8;

// Repack B[K][N] into VNNI format for Intel XMX DPAS (int8).
// For int8, OpsPerChannel = 4, so 4 consecutive K-elements are packed
// into a 32-bit word per column.
// Hardware byte offset for B[k][n] is: (k/4)*32 + n*4 + (k%4)
void repack_b_vnni(const int8_t B_in[K][N], int8_t* out) {
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            int pos = (k / 4) * 32 + n * 4 + (k % 4);
            out[pos] = B_in[k][n];
        }
    }
}

bool test_dpas_1x32x8(sycl::queue& q) {
    constexpr int M = 1;
    constexpr int SystolicDepth = 8;
    constexpr int RepeatCount   = 1;

    std::vector<int8_t> hA(M * K);
    int8_t hB_raw[K][N];
    std::vector<int8_t> hB_vnni(K * N);
    std::vector<int32_t> hC(M * N, 0);

    // Known test values
    for (int k = 0; k < K; ++k) hA[k] = int8_t((k * 3 + 1) % 11 - 5);
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            hB_raw[k][n] = int8_t((k * 7 + n * 2 + 3) % 13 - 6);
        }
    }
    repack_b_vnni(hB_raw, hB_vnni.data());

    auto *dA = sycl::malloc_device<int8_t>(M * K, q);
    auto *dB = sycl::malloc_device<int8_t>(K * N, q);
    auto *dC = sycl::malloc_device<int32_t>(M * N, q);

    q.memcpy(dA, hA.data(), M * K).wait();
    q.memcpy(dB, hB_vnni.data(), K * N).wait();
    q.memcpy(dC, hC.data(), M * N * sizeof(int32_t)).wait();

    q.single_task([=]() SYCL_ESIMD_KERNEL {
        esimd::simd<int8_t,  M * K> A = esimd::block_load<int8_t,  M * K>(dA);
        esimd::simd<int8_t,  K * N> B = esimd::block_load<int8_t,  K * N>(dB);
        esimd::simd<int32_t, M * N> C = 0;

        auto result = xmx::dpas<
            SystolicDepth, RepeatCount,
            int32_t, int32_t,
            int8_t, int8_t,
            xmx::dpas_argument_type::s8,
            xmx::dpas_argument_type::s8,
            M * N,   // N  = 8
            K * N,   // BN = 256
            M * K    // AN = 32
        >(C, B, A);

        esimd::block_store<int32_t>(dC, result);
    }).wait();

    q.memcpy(hC.data(), dC, M * N * sizeof(int32_t)).wait();

    bool pass = true;
    for (int n = 0; n < N; ++n) {
        int32_t expected = 0;
        for (int k = 0; k < K; ++k) {
            expected += int32_t(hA[k]) * int32_t(hB_raw[k][n]);
        }
        if (hC[n] != expected) {
            printf("  [1x32x8] FAIL C[%d]: expected %d, got %d\n", n, expected, hC[n]);
            pass = false;
        }
    }

    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
    return pass;
}

bool test_dpas_8x32x8_gemv(sycl::queue& q) {
    constexpr int M = 8;
    constexpr int SystolicDepth = 8;
    constexpr int RepeatCount   = 8;

    std::vector<int8_t> hA(M * K);
    int8_t hB_raw[K][N];
    std::vector<int8_t> hB_vnni(K * N);
    std::vector<int32_t> hC(M * N, 0);

    // Known test values
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            hA[m * K + k] = int8_t((m * 5 + k * 3 + 2) % 15 - 7);
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            hB_raw[k][n] = int8_t((k * 11 + n * 3 + 5) % 17 - 8);
        }
    }
    repack_b_vnni(hB_raw, hB_vnni.data());

    auto *dA = sycl::malloc_device<int8_t>(M * K, q);
    auto *dB = sycl::malloc_device<int8_t>(K * N, q);
    auto *dC = sycl::malloc_device<int32_t>(M * N, q);

    q.memcpy(dA, hA.data(), M * K).wait();
    q.memcpy(dB, hB_vnni.data(), K * N).wait();
    q.memcpy(dC, hC.data(), M * N * sizeof(int32_t)).wait();

    q.single_task([=]() SYCL_ESIMD_KERNEL {
        esimd::simd<int8_t,  M * K> A = esimd::block_load<int8_t,  M * K>(dA);
        esimd::simd<int8_t,  K * N> B = esimd::block_load<int8_t,  K * N>(dB);
        esimd::simd<int32_t, M * N> C = 0;

        auto result = xmx::dpas<
            SystolicDepth, RepeatCount,
            int32_t, int32_t,
            int8_t, int8_t,
            xmx::dpas_argument_type::s8,
            xmx::dpas_argument_type::s8,
            M * N,   // N  = 64
            K * N,   // BN = 256
            M * K    // AN = 256
        >(C, B, A);

        esimd::block_store<int32_t>(dC, result);
    }).wait();

    q.memcpy(hC.data(), dC, M * N * sizeof(int32_t)).wait();

    bool pass = true;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t expected = 0;
            for (int k = 0; k < K; ++k) {
                expected += int32_t(hA[m * K + k]) * int32_t(hB_raw[k][n]);
            }
            int idx = m * N + n;
            if (hC[idx] != expected) {
                printf("  [8x32x8] FAIL C[%d][%d] (idx=%d): expected %d, got %d\n",
                       m, n, idx, expected, hC[idx]);
                pass = false;
            }
        }
    }

    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
    return pass;
}

int main() {
    try {
        sycl::queue q(sycl::default_selector_v);
        printf("Device: %s\n",
               q.get_device().get_info<sycl::info::device::name>().c_str());

        bool pass1 = test_dpas_1x32x8(q);
        printf("ESIMD DPAS INT8 1x32x8: %s\n", pass1 ? "PASS" : "FAIL");

        bool pass2 = test_dpas_8x32x8_gemv(q);
        printf("ESIMD DPAS INT8 8x32x8 GEMV: %s\n", pass2 ? "PASS" : "FAIL");

        return (pass1 && pass2) ? 0 : 1;
    } catch (sycl::exception& e) {
        printf("SYCL exception: %s\n", e.what());
        return 1;
    }
}
