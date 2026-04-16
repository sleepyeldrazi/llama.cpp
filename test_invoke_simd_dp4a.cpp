// Test invoke_simd with ESIMD dp4a from regular SYCL kernel
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/invoke_simd.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>

namespace esimd = sycl::ext::intel::esimd;
using namespace sycl::ext::oneapi::experimental;

[[intel::device_indirectly_callable]] __DPCPP_SYCL_EXTERNAL __regcall
esimd::simd<int, 32> esimd_dp4a_32(esimd::simd<unsigned int, 32> a,
                                    esimd::simd<int, 32> b,
                                    esimd::simd<int, 32> c) {
    return esimd::dp4a(a, b, c);
}

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    
    unsigned int a[32];
    int b[32];
    int c[32];
    int out[32];
    
    for (int i = 0; i < 32; i++) {
        a[i] = 0x01010101;
        b[i] = 0x01010101;
        c[i] = 0;
    }
    
    sycl::buffer<unsigned int> a_buf(a, 32);
    sycl::buffer<int> b_buf(b, 32);
    sycl::buffer<int> c_buf(c, 32);
    sycl::buffer<int> out_buf(out, 32);
    
    q.submit([&](sycl::handler& h) {
        auto a_acc = a_buf.get_access<sycl::access::mode::read>(h);
        auto b_acc = b_buf.get_access<sycl::access::mode::read>(h);
        auto c_acc = c_buf.get_access<sycl::access::mode::read>(h);
        auto out_acc = out_buf.get_access<sycl::access::mode::write>(h);
        
        h.parallel_for(sycl::nd_range<1>(32, 32),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                int gid = item.get_global_id(0);
                auto sg = item.get_sub_group();
                
                int res = invoke_simd(sg, esimd_dp4a_32,
                                      a_acc[gid], b_acc[gid], c_acc[gid]);
                out_acc[gid] = res;
            });
    }).wait();
    
    auto out_acc = out_buf.get_access<sycl::access::mode::read>();
    bool ok = true;
    for (int i = 0; i < 32; i++) {
        if (out_acc[i] != 4) {
            printf("FAIL at %d: expected 4, got %d\n", i, out_acc[i]);
            ok = false;
        }
    }
    if (ok) printf("PASS: all results = 4\n");
    return ok ? 0 : 1;
}
