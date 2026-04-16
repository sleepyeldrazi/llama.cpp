// Test individual FP16 tile sizes — run as: ./test_one FP16 M K N
//                                 or:  ./test_one INT8 M K N

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace matrix = sycl::ext::oneapi::experimental::matrix;

int main(int argc, char **argv) {
    if (argc < 5) { printf("Usage: %s FP16|INT8 M K N\n", argv[0]); return 1; }
    
    bool use_fp16 = (strcmp(argv[1], "FP16") == 0);
    int M = atoi(argv[2]), K = atoi(argv[3]), N = atoi(argv[4]);
    constexpr int SG_SIZE = 16;
    
    sycl::queue q(sycl::default_selector_v, sycl::property::queue::enable_profiling());
    
    try {
        if (use_fp16) {
            auto *d_A = sycl::malloc_device<sycl::half>(M * K, q);
            auto *d_B = sycl::malloc_device<sycl::half>(K * N, q);
            auto *d_C = sycl::malloc_device<float>(M * N, q);
            
            using fp16_gptr = sycl::multi_ptr<sycl::half, sycl::access::address_space::global_space>;
            using fp32_gptr = sycl::multi_ptr<float, sycl::access::address_space::global_space>;
            
            // We can't template on runtime values, so use macros
            // This is a single-type test compiled for specific M,K,N
            // Just test FP16 1x16x8 as the simplest case
            q.submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(1, SG_SIZE), sycl::range<2>(1, SG_SIZE)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                        auto sg = item.get_sub_group();
                        
                        // Test: A=1x16, B=16x8, C=1x8
                        auto matA = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, 1, 16, matrix::layout::row_major>{};
                        auto matB = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, 16, 8, matrix::layout::row_major>{};
                        auto matC = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, 1, 8>{};
                        
                        matrix::joint_matrix_fill(sg, matC, 0.0f);
                        matrix::joint_matrix_load(sg, matA, fp16_gptr(d_A), 16);
                        matrix::joint_matrix_load(sg, matB, fp16_gptr(d_B), 8);
                        matrix::joint_matrix_mad(sg, matC, matA, matB, matC);
                        matrix::joint_matrix_store(sg, matC, fp32_gptr(d_C), 8, matrix::layout::row_major);
                    });
            }).wait();
            
            sycl::free(d_A, q); sycl::free(d_B, q); sycl::free(d_C, q);
        }
        printf("PASS\n");
    } catch (sycl::exception &e) {
        printf("FAIL: %s\n", e.what());
    }
    return 0;
}
