#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>

namespace matrix = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr int SG = 16;
    
    using bf16p = sycl::multi_ptr<bf16, sycl::access::address_space::global_space>;
    using f32p = sycl::multi_ptr<float, sycl::access::address_space::global_space>;
    
    auto *dA = sycl::malloc_device<bf16>(8*16, q);
    auto *dB = sycl::malloc_device<bf16>(16*8, q);
    auto *dC = sycl::malloc_device<float>(8*8, q);
    q.wait();
    
    printf("Testing BF16 8x16x8 (packed B)...\n");
    try {
    q.submit([&](sycl::handler& cgh){
        cgh.parallel_for(
            sycl::nd_range<2>({1,SG},{1,SG}),
            [=](sycl::nd_item<2>item)[[sycl::reqd_sub_group_size(SG)]]{
                auto sg = item.get_sub_group();
                matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, 8, 16, matrix::layout::row_major> a{};
                // Intel examples use 'packed' layout for B with bf16
                matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, 16, 8, matrix::layout::ext_intel_packed> b{};
                matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, 8, 8> c{};
                matrix::joint_matrix_fill(sg, c, 0.0f);
                matrix::joint_matrix_load(sg, a, bf16p(dA), 16);
                matrix::joint_matrix_load(sg, b, bf16p(dB), 16);
                matrix::joint_matrix_mad(sg, c, a, b, c);
                matrix::joint_matrix_store(sg, c, f32p(dC), 8, matrix::layout::row_major);
            });
    }).wait();
    printf("BF16 8x16x8 (packed B): PASS!\n");
    } catch (sycl::exception& e) { printf("BF16 8x16x8 (packed B): FAIL - %s\n", e.what()); }
    
    sycl::free(dA, q); sycl::free(dB, q); sycl::free(dC, q);
    return 0;
}
