#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>

namespace matrix = sycl::ext::oneapi::experimental::matrix;

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr int SG = 16;
    
    using f16p = sycl::multi_ptr<sycl::half, sycl::access::address_space::global_space>;
    using f32p = sycl::multi_ptr<float, sycl::access::address_space::global_space>;
    
    auto *dA = sycl::malloc_device<sycl::half>(16, q);
    auto *dB = sycl::malloc_device<sycl::half>(128, q);
    auto *dC = sycl::malloc_device<float>(8, q);
    q.wait();
    
    printf("Launching FP16 1x16x8 kernel...\n");
    try {
    q.submit([&](sycl::handler& cgh){
        cgh.parallel_for(
            sycl::nd_range<2>({1,SG},{1,SG}),
            [=](sycl::nd_item<2>item)[[sycl::reqd_sub_group_size(SG)]]{
                auto sg = item.get_sub_group();
                matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, 1, 16, matrix::layout::row_major> a{};
                matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, 16, 8, matrix::layout::row_major> b{};
                matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, 1, 8> c{};
                matrix::joint_matrix_fill(sg, c, 0.0f);
                matrix::joint_matrix_load(sg, a, f16p(dA), 16);
                matrix::joint_matrix_load(sg, b, f16p(dB), 8);
                matrix::joint_matrix_mad(sg, c, a, b, c);
                matrix::joint_matrix_store(sg, c, f32p(dC), 8, matrix::layout::row_major);
            });
    }).wait();
    printf("PASS\n");
    } catch (sycl::exception& e) { printf("FAIL: %s\n", e.what()); }
    
    sycl::free(dA, q); sycl::free(dB, q); sycl::free(dC, q);
    return 0;
}
