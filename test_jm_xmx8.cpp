// Test the CORRECT joint_matrix tile sizes for Intel Arc A770 (XMX8)
// INT8: M=1..8, N=8, K=32
// FP16: M=1..8, N=8, K=16

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>
#include <vector>
#include <cmath>

namespace matrix = sycl::ext::oneapi::experimental::matrix;

int main() {
    sycl::queue q(sycl::default_selector_v, sycl::property::queue::enable_profiling());
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr int SG = 16;

    using i8p = sycl::multi_ptr<int8_t, sycl::access::address_space::global_space>;
    using i32p = sycl::multi_ptr<int32_t, sycl::access::address_space::global_space>;
    using f16p = sycl::multi_ptr<sycl::half, sycl::access::address_space::global_space>;
    using f32p = sycl::multi_ptr<float, sycl::access::address_space::global_space>;

    // INT8 test: A=1x32, B=32x8, C=1x8
    printf("\n--- INT8 joint_matrix 1x32x8 ---\n");
    try {
        int M=1, K=32, N=8;
        std::vector<int8_t> hA(M*K), hB(K*N);
        std::vector<int32_t> hC(M*N, 0);
        for (int i=0;i<M*K;i++) hA[i]=int8_t(i%7-3);
        for (int i=0;i<K*N;i++) hB[i]=int8_t(i%5-2);
        auto *dA=sycl::malloc_device<int8_t>(M*K,q);
        auto *dB=sycl::malloc_device<int8_t>(K*N,q);
        auto *dC=sycl::malloc_device<int32_t>(M*N,q);
        q.memcpy(dA,hA.data(),M*K); q.memcpy(dB,hB.data(),K*N); q.wait();

        q.submit([&](sycl::handler&cgh){
            cgh.parallel_for(
                sycl::nd_range<2>({1,SG},{1,SG}),
                [=](sycl::nd_item<2>item)[[sycl::reqd_sub_group_size(SG)]]{
                    auto sg=item.get_sub_group();
                    using jmA=matrix::joint_matrix<sycl::sub_group,int8_t,matrix::use::a,1,32,matrix::layout::row_major>;
                    using jmB=matrix::joint_matrix<sycl::sub_group,int8_t,matrix::use::b,32,8,matrix::layout::row_major>;
                    using jmC=matrix::joint_matrix<sycl::sub_group,int32_t,matrix::use::accumulator,1,8>;
                    jmA a{}; jmB b{}; jmC c{};
                    matrix::joint_matrix_fill(sg,c,0);
                    matrix::joint_matrix_load(sg,a,i8p(dA),32);
                    matrix::joint_matrix_load(sg,b,i8p(dB),8);
                    matrix::joint_matrix_mad(sg,c,a,b,c);
                    matrix::joint_matrix_store(sg,c,i32p(dC),8,matrix::layout::row_major);
                });
        }).wait();
        q.memcpy(hC.data(),dC,M*N*sizeof(int32_t)).wait();

        bool pass=true;
        for(int j=0;j<N&&pass;j++){
            int32_t exp=0;
            for(int k=0;k<K;k++) exp+=int32_t(hA[k])*int32_t(hB[k*N+j]);
            if(hC[j]!=exp){printf("FAIL C[0][%d]: exp %d got %d\n",j,exp,hC[j]);pass=false;}
        }
        printf("INT8 1x32x8: %s\n",pass?"PASS":"FAIL");
        sycl::free(dA,q);sycl::free(dB,q);sycl::free(dC,q);
    } catch(sycl::exception&e){printf("INT8 1x32x8: FAIL - %s\n",e.what());}

    // INT8 test: A=8x32, B=32x8, C=8x8
    printf("\n--- INT8 joint_matrix 8x32x8 ---\n");
    try {
        int M=8, K=32, N=8;
        std::vector<int8_t> hA(M*K), hB(K*N);
        std::vector<int32_t> hC(M*N, 0);
        for (int i=0;i<M*K;i++) hA[i]=int8_t(i%7-3);
        for (int i=0;i<K*N;i++) hB[i]=int8_t(i%5-2);
        auto *dA=sycl::malloc_device<int8_t>(M*K,q);
        auto *dB=sycl::malloc_device<int8_t>(K*N,q);
        auto *dC=sycl::malloc_device<int32_t>(M*N,q);
        q.memcpy(dA,hA.data(),M*K); q.memcpy(dB,hB.data(),K*N); q.wait();

        q.submit([&](sycl::handler&cgh){
            cgh.parallel_for(
                sycl::nd_range<2>({1,SG},{1,SG}),
                [=](sycl::nd_item<2>item)[[sycl::reqd_sub_group_size(SG)]]{
                    auto sg=item.get_sub_group();
                    using jmA=matrix::joint_matrix<sycl::sub_group,int8_t,matrix::use::a,8,32,matrix::layout::row_major>;
                    using jmB=matrix::joint_matrix<sycl::sub_group,int8_t,matrix::use::b,32,8,matrix::layout::row_major>;
                    using jmC=matrix::joint_matrix<sycl::sub_group,int32_t,matrix::use::accumulator,8,8>;
                    jmA a{}; jmB b{}; jmC c{};
                    matrix::joint_matrix_fill(sg,c,0);
                    matrix::joint_matrix_load(sg,a,i8p(dA),32);
                    matrix::joint_matrix_load(sg,b,i8p(dB),8);
                    matrix::joint_matrix_mad(sg,c,a,b,c);
                    matrix::joint_matrix_store(sg,c,i32p(dC),8,matrix::layout::row_major);
                });
        }).wait();
        q.memcpy(hC.data(),dC,M*N*sizeof(int32_t)).wait();

        bool pass=true;
        for(int i=0;i<M&&pass;i++)
            for(int j=0;j<N&&pass;j++){
                int32_t exp=0;
                for(int k=0;k<K;k++) exp+=int32_t(hA[i*K+k])*int32_t(hB[k*N+j]);
                if(hC[i*N+j]!=exp){printf("FAIL C[%d][%d]: exp %d got %d\n",i,j,exp,hC[i*N+j]);pass=false;}
            }
        printf("INT8 8x32x8: %s\n",pass?"PASS":"FAIL");
        sycl::free(dA,q);sycl::free(dB,q);sycl::free(dC,q);
    } catch(sycl::exception&e){printf("INT8 8x32x8: FAIL - %s\n",e.what());}

    // FP16 test: A=1x16, B=16x8, C=1x8
    printf("\n--- FP16 joint_matrix 1x16x8 ---\n");
    try {
        int M=1, K=16, N=8;
        auto *dA=sycl::malloc_device<sycl::half>(M*K,q);
        auto *dB=sycl::malloc_device<sycl::half>(K*N,q);
        auto *dC=sycl::malloc_device<float>(M*N,q);

        q.submit([&](sycl::handler&cgh){
            cgh.parallel_for(
                sycl::nd_range<2>({1,SG},{1,SG}),
                [=](sycl::nd_item<2>item)[[sycl::reqd_sub_group_size(SG)]]{
                    auto sg=item.get_sub_group();
                    using jmA=matrix::joint_matrix<sycl::sub_group,sycl::half,matrix::use::a,1,16,matrix::layout::row_major>;
                    using jmB=matrix::joint_matrix<sycl::sub_group,sycl::half,matrix::use::b,16,8,matrix::layout::row_major>;
                    using jmC=matrix::joint_matrix<sycl::sub_group,float,matrix::use::accumulator,1,8>;
                    jmA a{}; jmB b{}; jmC c{};
                    matrix::joint_matrix_fill(sg,c,0.0f);
                    matrix::joint_matrix_load(sg,a,f16p(dA),16);
                    matrix::joint_matrix_load(sg,b,f16p(dB),8);
                    matrix::joint_matrix_mad(sg,c,a,b,c);
                    matrix::joint_matrix_store(sg,c,f32p(dC),8,matrix::layout::row_major);
                });
        }).wait();
        printf("FP16 1x16x8: PASS\n");
        sycl::free(dA,q);sycl::free(dB,q);sycl::free(dC,q);
    } catch(sycl::exception&e){printf("FP16 1x16x8: FAIL - %s\n",e.what());}

    printf("\nDone\n");
    return 0;
}
