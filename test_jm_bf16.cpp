// Test bfloat16 joint_matrix on Intel Arc A770
// The Intel examples use bfloat16, not fp16 or int8

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>

namespace matrix = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using bf16 = sycl::ext::oneapi::experimental::bfloat16;

int main() {
    sycl::queue q(sycl::default_selector_v, sycl::property::queue::enable_profiling());
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    
    constexpr int SG_SIZE = 16;
    constexpr int M = 8, K = 16, N = 16;
    
    auto *d_A = sycl::malloc_device<bf16>(M * K, q);
    auto *d_B = sycl::malloc_device<bf16>(K * N, q);
    auto *d_C = sycl::malloc_device<float>(M * N, q);
    
    // Initialize
    std::vector<bf16> h_A(M * K, bf16(1.0f));
    std::vector<bf16> h_B(K * N, bf16(1.0f));
    q.memcpy(d_A, h_A.data(), M * K * sizeof(bf16));
    q.memcpy(d_B, h_B.data(), K * N * sizeof(bf16));
    q.wait();
    
    using bf16_gptr = sycl::multi_ptr<bf16, sycl::access::address_space::global_space>;
    using fp32_gptr = sycl::multi_ptr<float, sycl::access::address_space::global_space>;
    
    try {
        // Test 1: BF16 8x16x16 with packed B layout (Intel example style)
        printf("Testing BF16 8x16x16 (packed B)...\n");
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(1, SG_SIZE), sycl::range<2>(1, SG_SIZE)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    auto sg = item.get_sub_group();
                    
                    using jmA = matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, 8, 16, matrix::layout::row_major>;
                    using jmB = matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, 16, 16, syclex::matrix::layout::packed>;
                    using jmC = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, 8, 16>;
                    
                    jmA matA{};
                    jmB matB{};
                    jmC matC{};
                    matrix::joint_matrix_fill(sg, matC, 0.0f);
                    matrix::joint_matrix_load(sg, matA, bf16_gptr(d_A), 16);
                    // For packed layout, stride = N * 2 (VNNI'd)
                    matrix::joint_matrix_load(sg, matB, bf16_gptr(d_B), 16 * 2);
                    matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
                    matrix::joint_matrix_store(sg, matC, fp32_gptr(d_C), 16, matrix::layout::row_major);
                });
        }).wait();
        printf("BF16 8x16x16 (packed B): PASS\n");
    } catch (sycl::exception &e) {
        printf("BF16 8x16x16 (packed B): FAIL - %s\n", e.what());
    }
    
    try {
        // Test 2: BF16 1x16x8 (smallest possible)
        printf("Testing BF16 1x16x8...\n");
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(1, SG_SIZE), sycl::range<2>(1, SG_SIZE)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    auto sg = item.get_sub_group();
                    
                    using jmA = matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, 1, 16, matrix::layout::row_major>;
                    using jmB = matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, 16, 8, matrix::layout::row_major>;
                    using jmC = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, 1, 8>;
                    
                    jmA matA{};
                    jmB matB{};
                    jmC matC{};
                    matrix::joint_matrix_fill(sg, matC, 0.0f);
                    matrix::joint_matrix_load(sg, matA, bf16_gptr(d_A), 16);
                    matrix::joint_matrix_load(sg, matB, bf16_gptr(d_B), 8);
                    matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
                    matrix::joint_matrix_store(sg, matC, fp32_gptr(d_C), 8, matrix::layout::row_major);
                });
        }).wait();
        printf("BF16 1x16x8: PASS\n");
    } catch (sycl::exception &e) {
        printf("BF16 1x16x8: FAIL - %s\n", e.what());
    }
    
    sycl::free(d_A, q); sycl::free(d_B, q); sycl::free(d_C, q);
    printf("Done\n");
    return 0;
}
