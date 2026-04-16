// Brute-force test of joint_matrix tile sizes on Intel Arc A770
// Tries many MxNxK combinations for FP16 and INT8 to find what works

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>
#include <string>

namespace matrix = sycl::ext::oneapi::experimental::matrix;
using fp16_gptr = sycl::multi_ptr<sycl::half, sycl::access::address_space::global_space>;
using fp32_gptr = sycl::multi_ptr<float, sycl::access::address_space::global_space>;
using i8_gptr = sycl::multi_ptr<int8_t, sycl::access::address_space::global_space>;
using i32_gptr = sycl::multi_ptr<int32_t, sycl::access::address_space::global_space>;

// Test a specific FP16 tile size
template <int M, int K, int N>
bool test_fp16_tile(sycl::queue &q) {
    constexpr int SG_SIZE = 16;
    auto *d_A = sycl::malloc_device<sycl::half>(M * K, q);
    auto *d_B = sycl::malloc_device<sycl::half>(K * N, q);
    auto *d_C = sycl::malloc_device<float>(M * N, q);
    
    bool ok = true;
    try {
        q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(1, SG_SIZE), sycl::range<2>(1, SG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                using jmA = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, M, K, matrix::layout::row_major>;
                using jmB = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, K, N, matrix::layout::row_major>;
                using jmC = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, M, N>;
                
                jmA matA{};
                jmB matB{};
                jmC matC{};
                matrix::joint_matrix_fill(sg, matC, 0.0f);
                matrix::joint_matrix_load(sg, matA, fp16_gptr(d_A), K);
                matrix::joint_matrix_load(sg, matB, fp16_gptr(d_B), N);
                matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
                matrix::joint_matrix_store(sg, matC, fp32_gptr(d_C), N, matrix::layout::row_major);
            }).wait();
    } catch (sycl::exception &e) {
        ok = false;
        // Extract the useful part of the error
        std::string msg = e.what();
        // Only print unique failures
        static std::string last_msg;
        if (msg != last_msg) {
            printf("  FP16 %dx%dx%d: %s\n", M, K, N, msg.substr(0, 120).c_str());
            last_msg = msg;
        }
    }
    
    sycl::free(d_A, q); sycl::free(d_B, q); sycl::free(d_C, q);
    return ok;
}

// Test a specific INT8 tile size
template <int M, int K, int N>
bool test_int8_tile(sycl::queue &q) {
    constexpr int SG_SIZE = 16;
    auto *d_A = sycl::malloc_device<int8_t>(M * K, q);
    auto *d_B = sycl::malloc_device<int8_t>(K * N, q);
    auto *d_C = sycl::malloc_device<int32_t>(M * N, q);
    
    bool ok = true;
    try {
        q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(1, SG_SIZE), sycl::range<2>(1, SG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                using jmA = matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::a, M, K, matrix::layout::row_major>;
                using jmB = matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::b, K, N, matrix::layout::row_major>;
                using jmC = matrix::joint_matrix<sycl::sub_group, int32_t, matrix::use::accumulator, M, N>;
                
                jmA matA{};
                jmB matB{};
                jmC matC{};
                matrix::joint_matrix_fill(sg, matC, 0);
                matrix::joint_matrix_load(sg, matA, i8_gptr(d_A), K);
                matrix::joint_matrix_load(sg, matB, i8_gptr(d_B), N);
                matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
                matrix::joint_matrix_store(sg, matC, i32_gptr(d_C), N, matrix::layout::row_major);
            }).wait();
    } catch (sycl::exception &e) {
        ok = false;
        std::string msg = e.what();
        static std::string last_msg;
        if (msg != last_msg) {
            printf("  INT8 %dx%dx%d: %s\n", M, K, N, msg.substr(0, 120).c_str());
            last_msg = msg;
        }
    }
    
    sycl::free(d_A, q); sycl::free(d_B, q); sycl::free(d_C, q);
    return ok;
}

int main() {
    sycl::queue q(sycl::default_selector_v, sycl::property::queue::enable_profiling());
    auto dev = q.get_device();
    printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    printf("\n");
    
    // Test FP16 tiles: try all common combinations
    // Xe-HPG DPAS hardware processes 8 rows × 16 columns × 8-deep for FP16
    // But SYCL joint_matrix may use different logical sizes
    printf("=== FP16 joint_matrix tile size test ===\n");
    
    // Try M=1,2,4,8 x K=8,16,32 x N=1,2,4,8,16,32
    for (int m : {1, 2, 4, 8}) {
        for (int k : {8, 16, 32}) {
            for (int n : {1, 2, 4, 8, 16, 32}) {
                bool ok = false;
                // Can't template with runtime values, so hardcode the common ones
                // Use a macro approach
                #define TEST_FP16(M_, K_, N_) \
                    if (m == M_ && k == K_ && n == N_) ok = test_fp16_tile<M_, K_, N_>(q);
                
                TEST_FP16(1, 8, 1) TEST_FP16(1, 8, 2) TEST_FP16(1, 8, 4)
                TEST_FP16(1, 8, 8) TEST_FP16(1, 8, 16) TEST_FP16(1, 8, 32)
                TEST_FP16(1, 16, 1) TEST_FP16(1, 16, 2) TEST_FP16(1, 16, 4)
                TEST_FP16(1, 16, 8) TEST_FP16(1, 16, 16) TEST_FP16(1, 16, 32)
                TEST_FP16(1, 32, 1) TEST_FP16(1, 32, 2) TEST_FP16(1, 32, 4)
                TEST_FP16(1, 32, 8) TEST_FP16(1, 32, 16) TEST_FP16(1, 32, 32)
                TEST_FP16(2, 8, 1) TEST_FP16(2, 8, 2) TEST_FP16(2, 8, 4)
                TEST_FP16(2, 8, 8) TEST_FP16(2, 8, 16) TEST_FP16(2, 8, 32)
                TEST_FP16(2, 16, 1) TEST_FP16(2, 16, 2) TEST_FP16(2, 16, 4)
                TEST_FP16(2, 16, 8) TEST_FP16(2, 16, 16) TEST_FP16(2, 16, 32)
                TEST_FP16(4, 8, 1) TEST_FP16(4, 8, 2) TEST_FP16(4, 8, 4)
                TEST_FP16(4, 8, 8) TEST_FP16(4, 8, 16) TEST_FP16(4, 8, 32)
                TEST_FP16(4, 16, 1) TEST_FP16(4, 16, 2) TEST_FP16(4, 16, 4)
                TEST_FP16(4, 16, 8) TEST_FP16(4, 16, 16) TEST_FP16(4, 16, 32)
                TEST_FP16(8, 8, 1) TEST_FP16(8, 8, 2) TEST_FP16(8, 8, 4)
                TEST_FP16(8, 8, 8) TEST_FP16(8, 8, 16) TEST_FP16(8, 8, 32)
                TEST_FP16(8, 16, 1) TEST_FP16(8, 16, 2) TEST_FP16(8, 16, 4)
                TEST_FP16(8, 16, 8) TEST_FP16(8, 16, 16) TEST_FP16(8, 16, 32)
                
                #undef TEST_FP16
                if (ok) printf("  FP16 %dx%dx%d: ✓ PASS\n", m, k, n);
            }
        }
    }
    
    printf("\n=== INT8 joint_matrix tile size test ===\n");
    for (int m : {1, 2, 4, 8}) {
        for (int k : {8, 16, 32, 64}) {
            for (int n : {1, 2, 4, 8, 16, 32}) {
                bool ok = false;
                #define TEST_INT8(M_, K_, N_) \
                    if (m == M_ && k == K_ && n == N_) ok = test_int8_tile<M_, K_, N_>(q);
                
                TEST_INT8(1, 8, 1) TEST_INT8(1, 8, 2) TEST_INT8(1, 8, 4)
                TEST_INT8(1, 8, 8) TEST_INT8(1, 8, 16) TEST_INT8(1, 8, 32)
                TEST_INT8(1, 16, 1) TEST_INT8(1, 16, 2) TEST_INT8(1, 16, 4)
                TEST_INT8(1, 16, 8) TEST_INT8(1, 16, 16) TEST_INT8(1, 16, 32)
                TEST_INT8(1, 32, 1) TEST_INT8(1, 32, 2) TEST_INT8(1, 32, 4)
                TEST_INT8(1, 32, 8) TEST_INT8(1, 32, 16) TEST_INT8(1, 32, 32)
                TEST_INT8(1, 64, 1) TEST_INT8(1, 64, 2) TEST_INT8(1, 64, 4)
                TEST_INT8(1, 64, 8) TEST_INT8(1, 64, 16) TEST_INT8(1, 64, 32)
                TEST_INT8(2, 8, 1) TEST_INT8(2, 8, 2) TEST_INT8(2, 8, 4)
                TEST_INT8(2, 8, 8) TEST_INT8(2, 8, 16) TEST_INT8(2, 8, 32)
                TEST_INT8(2, 16, 1) TEST_INT8(2, 16, 2) TEST_INT8(2, 16, 4)
                TEST_INT8(2, 16, 8) TEST_INT8(2, 16, 16) TEST_INT8(2, 16, 32)
                TEST_INT8(2, 32, 1) TEST_INT8(2, 32, 2) TEST_INT8(2, 32, 4)
                TEST_INT8(2, 32, 8) TEST_INT8(2, 32, 16) TEST_INT8(2, 32, 32)
                TEST_INT8(4, 8, 1) TEST_INT8(4, 8, 2) TEST_INT8(4, 8, 4)
                TEST_INT8(4, 8, 8) TEST_INT8(4, 8, 16) TEST_INT8(4, 8, 32)
                TEST_INT8(4, 16, 1) TEST_INT8(4, 16, 2) TEST_INT8(4, 16, 4)
                TEST_INT8(4, 16, 8) TEST_INT8(4, 16, 16) TEST_INT8(4, 16, 32)
                TEST_INT8(4, 32, 1) TEST_INT8(4, 32, 2) TEST_INT8(4, 32, 4)
                TEST_INT8(4, 32, 8) TEST_INT8(4, 32, 16) TEST_INT8(4, 32, 32)
                TEST_INT8(8, 8, 1) TEST_INT8(8, 8, 2) TEST_INT8(8, 8, 4)
                TEST_INT8(8, 8, 8) TEST_INT8(8, 8, 16) TEST_INT8(8, 8, 32)
                TEST_INT8(8, 16, 1) TEST_INT8(8, 16, 2) TEST_INT8(8, 16, 4)
                TEST_INT8(8, 16, 8) TEST_INT8(8, 16, 16) TEST_INT8(8, 16, 32)
                TEST_INT8(8, 32, 1) TEST_INT8(8, 32, 2) TEST_INT8(8, 32, 4)
                TEST_INT8(8, 32, 8) TEST_INT8(8, 32, 16) TEST_INT8(8, 32, 32)
                
                #undef TEST_INT8
                if (ok) printf("  INT8 %dx%dx%d: ✓ PASS\n", m, k, n);
            }
        }
    }
    
    printf("\n=== Done ===\n");
    return 0;
}
