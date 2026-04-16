// OpenCL Q4_0 GEMV benchmark using dot_acc_sat_4x8packed
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>

static inline float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) f = sign;
    else if (exp == 31) f = sign | (255u << 23) | (mant << 13);
    else f = sign | ((exp + 112u) << 23) | (mant << 13);
    union { uint32_t i; float f; } u; u.i = f; return u.f;
}

const char *src = R"(
inline float h2f(uint h) {
    uint sign = (h >> 15) << 31;
    uint exp = (h >> 10) & 0x1F;
    uint mant = h & 0x3FF;
    uint f;
    if (exp == 0) f = sign;
    else if (exp == 31) f = sign | (255u << 23) | (mant << 13);
    else f = sign | ((exp + 112u) << 23) | (mant << 13);
    return as_float(f);
}

__kernel void q4_0_gemv_scalar(
    __global const char*   act_q8,
    __global const uint*   act_ds,
    __global const uchar*  wgt_qs,
    __global const ushort* wgt_d,
    __global float*        output,
    const int K,
    const int nrows
) {
    int col = get_global_id(0);
    if (col >= nrows) return;
    
    int nblocks = K / 32;
    __global const uchar* my_qs = wgt_qs + col * (K / 2);
    __global const ushort* my_d = wgt_d + col * nblocks;
    
    float acc = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        uint ds = act_ds[b];
        float d_a = h2f(ds & 0xFFFF);
        float sum_a = h2f((ds >> 16) & 0xFFFF);
        
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            uchar bv = my_qs[b * 16 + j];
            int lo = (int)(bv & 0xF);
            int hi = (int)((bv >> 4) & 0xF);
            isum += lo * (int)act_q8[b * 32 + j * 2];
            isum += hi * (int)act_q8[b * 32 + j * 2 + 1];
        }
        float d_w = h2f(my_d[b]);
        acc += d_w * ((float)isum * d_a - 8.0f * sum_a);
    }
    output[col] = acc;
}

__kernel void q4_0_gemv_dotacc(
    __global const char*   act_q8,
    __global const uint*   act_ds,
    __global const uchar*  wgt_qs,
    __global const ushort* wgt_d,
    __global float*        output,
    const int K,
    const int nrows
) {
    int col = get_global_id(0);
    if (col >= nrows) return;
    
    int nblocks = K / 32;
    __global const uchar* my_qs = wgt_qs + col * (K / 2);
    __global const ushort* my_d = wgt_d + col * nblocks;
    
    float acc = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        uint ds = act_ds[b];
        float d_a = h2f(ds & 0xFFFF);
        float sum_a = h2f((ds >> 16) & 0xFFFF);
        
        int isum = 0;
        __global const uint* qs32 = (__global const uint*)(my_qs + b * 16);
        __global const int*  act32 = (__global const int*)(act_q8 + b * 32);
        
        for (int j = 0; j < 4; j++) {
            uint qs = qs32[j];
            uint lo = qs & 0x0F0F0F0F;
            uint hi = (qs >> 4) & 0x0F0F0F0F;
            uint act_lo = as_uint(act32[j * 2 + 0]);
            uint act_hi = as_uint(act32[j * 2 + 1]);
            isum = dot_acc_sat_4x8packed_us_int(lo, act_lo, isum);
            isum = dot_acc_sat_4x8packed_us_int(hi, act_hi, isum);
        }
        float d_w = h2f(my_d[b]);
        acc += d_w * ((float)isum * d_a - 8.0f * sum_a);
    }
    output[col] = acc;
}
)";

cl_device_id find_gpu() {
    cl_platform_id p[16]; cl_uint n;
    clGetPlatformIDs(16, p, &n);
    for (cl_uint i = 0; i < n; i++) {
        char name[256];
        clGetPlatformInfo(p[i], CL_PLATFORM_NAME, 256, name, NULL);
        if (strstr(name, "OpenCL Graphics")) {
            cl_device_id d;
            clGetDeviceIDs(p[i], CL_DEVICE_TYPE_GPU, 1, &d, NULL);
            return d;
        }
    }
    return NULL;
}

int main() {
    cl_device_id dev = find_gpu();
    char dname[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, dname, NULL);
    printf("Device: %s\n", dname);
    
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, 0, &err);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[16384];
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 16384, log, NULL);
        printf("Build failed:\n%s\n", log); return 1;
    }
    printf("Compiled\n\n");
    
    auto bench = [&](const char* name, const char* kname, int nrows, int ncols, int iters) {
        int nblocks = ncols / 32;
        std::vector<char> act(ncols);
        std::vector<uint32_t> ds(nblocks);
        std::vector<uint8_t> wgt(nrows * ncols / 2);
        std::vector<uint16_t> wd(nrows * nblocks);
        
        for (int i = 0; i < ncols; i++) act[i] = (int8_t)((i * 7 + 13) % 256);
        for (auto &v : wgt) v = rand() % 256;
        for (int i = 0; i < nrows * nblocks; i++) wd[i] = 0x3C00;  // d_w = 1.0
        for (int b = 0; b < nblocks; b++) {
            float s = 0;
            for (int k = 0; k < 32; k++) s += (float)act[b*32+k];
            uint16_t sh_bits; 
            // Create half-precision 1.0 for d_a and half-precision sum for sum_a
            uint16_t one = 0x3C00;
            uint16_t sumh;
            // Approximate: just pack s as half
            // For benchmark we just use 0x3C00 | (0x3C00 << 16) to keep d_a=1, sum_a=1
            ds[b] = 0x3C00 | (0x3C00u << 16);
        }
        
        cl_mem d_act = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, ncols, act.data(), &err);
        cl_mem d_ds = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, nblocks*4, ds.data(), &err);
        cl_mem d_wgt = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wgt.size(), wgt.data(), &err);
        cl_mem d_wd = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wd.size()*2, wd.data(), &err);
        cl_mem d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, nrows*4, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, kname, &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &d_act);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_ds);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_wgt);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_wd);
        clSetKernelArg(k, 4, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 5, sizeof(int), (int[]){ncols});
        clSetKernelArg(k, 6, sizeof(int), (int[]){nrows});
        
        size_t g = ((nrows+63)/64)*64, l = 64;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++)
            clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double,std::milli>(t1-t0).count() / iters;
        double gb = (double)(nrows*ncols/2 + ncols) / 1e6;
        printf("%s %dx%d: %.3f ms, %.1f GB/s\n", name, nrows, ncols, ms, gb/ms);
        
        clReleaseMemObject(d_act); clReleaseMemObject(d_ds);
        clReleaseMemObject(d_wgt); clReleaseMemObject(d_wd);
        clReleaseMemObject(d_out); clReleaseKernel(k);
    };
    
    bench("scalar", "q4_0_gemv_scalar", 4096, 4096, 100);
    bench("dotacc", "q4_0_gemv_dotacc", 4096, 4096, 100);
    bench("scalar", "q4_0_gemv_scalar", 4608, 4096, 100);
    bench("dotacc", "q4_0_gemv_dotacc", 4608, 4096, 100);
    
    clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
