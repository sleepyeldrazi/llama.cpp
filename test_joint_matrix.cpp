// Test: Can we use joint_matrix for FP16/INT8 GEMM on Intel Arc?
// Build: icpx -fsycl -O3 test_joint_matrix.cpp -o test_joint_matrix

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

namespace matrix = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;

// FP16 test: Use smaller tiles supported by Xe-HPG
// Xe-HPG DPAS: 1x8 systolic, so M=1, N=8, K=16 for FP16
void test_fp16_joint_matrix(sycl::queue &q) {
    constexpr int M = 8, K = 16, N = 8;
    constexpr int TILE_M = 1, TILE_K = 16, TILE_N = 8;  // Xe-HPG native
    constexpr int SG_SIZE = 16;

    // Allocate
    std::vector<sycl::half> h_A(M * K), h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);

    for (int i = 0; i < M * K; i++) h_A[i] = sycl::half(float(i % 7 - 3));
    for (int i = 0; i < K * N; i++) h_B[i] = sycl::half(float(i % 5 - 2));

    auto *d_A = sycl::malloc_device<sycl::half>(M * K, q);
    auto *d_B = sycl::malloc_device<sycl::half>(K * N, q);
    auto *d_C = sycl::malloc_device<float>(M * N, q);
    q.memcpy(d_A, h_A.data(), M * K * sizeof(sycl::half));
    q.memcpy(d_B, h_B.data(), K * N * sizeof(sycl::half));
    q.wait();

    using fp16_gptr = sycl::multi_ptr<sycl::half, sycl::access::address_space::global_space>;
    using fp32_gptr = sycl::multi_ptr<float, sycl::access::address_space::global_space>;

    // Each work-group handles one M tile of 1 row
    // Multiple work-groups for multiple M rows
    q.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(M, 1),
            sycl::range<2>(1, SG_SIZE)
        ),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            int m_off = item.get_group(0);  // One row per work-group

            using jmA = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, TILE_M, TILE_K, matrix::layout::row_major>;
            using jmB = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, TILE_K, TILE_N, matrix::layout::row_major>;
            using jmC = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, TILE_M, TILE_N>;

            jmC matC{};
            matrix::joint_matrix_fill(sg, matC, 0.0f);

            for (int k = 0; k < K; k += TILE_K) {
                jmA matA{};
                matrix::joint_matrix_load(sg, matA, fp16_gptr(d_A + m_off * K + k), K);
                jmB matB{};
                matrix::joint_matrix_load(sg, matB, fp16_gptr(d_B + k * N), N);
                matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
            }

            matrix::joint_matrix_store(sg, matC, fp32_gptr(d_C + m_off * N), N, matrix::layout::row_major);
        }).wait();

    q.memcpy(h_C.data(), d_C, M * N * sizeof(float)).wait();

    bool pass = true;
    for (int i = 0; i < M && pass; i++) {
        for (int j = 0; j < N && pass; j++) {
            float expected = 0.0f;
            for (int k = 0; k < K; k++)
                expected += float(h_A[i * K + k]) * float(h_B[k * N + j]);
            float diff = fabsf(h_C[i * N + j] - expected);
            if (diff > 1.0f) {
                printf("FP16 FAIL C[%d][%d]: expected %.1f, got %.1f\n", i, j, expected, h_C[i * N + j]);
                pass = false;
            }
        }
    }
    printf("FP16 joint_matrix (8x16x16): %s\n", pass ? "PASS" : "FAIL");

    sycl::free(d_A, q); sycl::free(d_B, q); sycl::free(d_C, q);
}

// INT8 test: Xe-HPG DPAS tile for INT8
// Try: M=1, N=8, K=32 (one DPAS instruction does 32 element dot product)
void test_int8_joint_matrix(sycl::queue &q) {
    constexpr int M = 8, K = 32, N = 8;
    constexpr int SG_SIZE = 16;

    std::vector<int8_t> h_A(M * K), h_B(K * N);
    std::vector<int32_t> h_C(M * N, 0);

    for (int i = 0; i < M * K; i++) h_A[i] = int8_t((i % 7) - 3);
    for (int i = 0; i < K * N; i++) h_B[i] = int8_t((i % 5) - 2);

    auto *d_A = sycl::malloc_device<int8_t>(M * K, q);
    auto *d_B = sycl::malloc_device<int8_t>(K * N, q);
    auto *d_C = sycl::malloc_device<int32_t>(M * N, q);
    q.memcpy(d_A, h_A.data(), M * K);
    q.memcpy(d_B, h_B.data(), K * N);
    q.wait();

    using i8_gptr = sycl::multi_ptr<int8_t, sycl::access::address_space::global_space>;
    using i32_gptr = sycl::multi_ptr<int32_t, sycl::access::address_space::global_space>;

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(1, SG_SIZE), sycl::range<2>(1, SG_SIZE)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();

            // A: 1x32 int8 (row-major) - one activation row chunk
            using jmA = matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::a, 1, 32, matrix::layout::row_major>;
            // B: 32x8 int8 (col-major/VNNI) - weight columns
            using jmB = matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::b, 32, 8, matrix::layout::col_major>;
            // C: 1x8 int32 accumulator
            using jmC = matrix::joint_matrix<sycl::sub_group, int32_t, matrix::use::accumulator, 1, 8>;

            jmA matA{};
            jmB matB{};
            jmC matC{};
            matrix::joint_matrix_fill(sg, matC, 0);

            matrix::joint_matrix_load(sg, matA, i8_gptr(d_A), K);
            matrix::joint_matrix_load(sg, matB, i8_gptr(d_B), N);
            matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
            matrix::joint_matrix_store(sg, matC, i32_gptr(d_C), N, matrix::layout::row_major);
        }).wait();

    q.memcpy(h_C.data(), d_C, M * N * sizeof(int32_t)).wait();

    bool pass = true;
    for (int i = 0; i < M && pass; i++) {
        for (int j = 0; j < N && pass; j++) {
            int32_t expected = 0;
            for (int k = 0; k < K; k++)
                expected += int32_t(h_A[i * K + k]) * int32_t(h_B[k * N + j]);
            if (h_C[i * N + j] != expected) {
                printf("INT8 FAIL C[%d][%d]: expected %d, got %d\n", i, j, expected, h_C[i * N + j]);
                pass = false;
            }
        }
    }
    printf("INT8 joint_matrix (8x16x32): %s\n", pass ? "PASS" : "FAIL");

    sycl::free(d_A, q); sycl::free(d_B, q); sycl::free(d_C, q);
}

void check_device(sycl::queue &q) {
    auto dev = q.get_device();
    printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    printf("Sub-group sizes:");
    for (auto s : dev.get_info<sycl::info::device::sub_group_sizes>()) printf(" %zu", s);
    printf("\n");
    printf("Max WG size: %zu\n", dev.get_info<sycl::info::device::max_work_group_size>());
    printf("SLM: %zu bytes\n", dev.get_info<sycl::info::device::local_mem_size>());
    printf("EUs: %u (Xe Cores: %u)\n",
           dev.get_info<sycl::info::device::max_compute_units>(),
           dev.get_info<sycl::info::device::max_compute_units>() / 16);
}

int main() {
    sycl::queue q(sycl::default_selector_v, sycl::property::queue::enable_profiling());
    printf("=== Joint Matrix / DPAS Test ===\n\n");
    check_device(q);
    printf("\n");

    printf("--- FP16 joint_matrix ---\n");
    try { test_fp16_joint_matrix(q); }
    catch (sycl::exception &e) { printf("FP16 FAILED: %s\n", e.what()); }

    printf("\n--- INT8 joint_matrix ---\n");
    try { test_int8_joint_matrix(q); }
    catch (sycl::exception &e) { printf("INT8 FAILED: %s\n", e.what()); }

    printf("\n=== Done ===\n");
    return 0;
}
