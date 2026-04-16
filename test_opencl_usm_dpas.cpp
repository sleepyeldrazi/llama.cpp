// Test OpenCL USM interop with dot_acc_sat_4x8packed Q4_0 GEMV
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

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

__kernel void q4_0_gemv_dotacc(
    __global const uchar*  wgt_qs,
    __global const ushort* wgt_d,
    __global const char*   act_q8,
    __global const uint*   act_ds,
    __global float*        output,
    const int K,
    const int nrows
) {
    int col = get_global_id(0);
    if (col >= nrows) return;
    
    int nblocks = K / 32;
    const uchar* my_qs = wgt_qs + col * (K / 2);
    const ushort* my_d = wgt_d + col * nblocks;
    
    float acc = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        uint ds = act_ds[b];
        float d_a = h2f(ds & 0xFFFF);
        float sum_a = h2f((ds >> 16) & 0xFFFF);
        
        int isum = 0;
        const uint* qs32 = (const uint*)(my_qs + b * 16);
        const int*  act32 = (const int*)(act_q8 + b * 32);
        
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
    
    // Load USM extension functions dynamically
    cl_platform_id plat = nullptr;
    cl_platform_id p[16]; cl_uint n;
    clGetPlatformIDs(16, p, &n);
    for (cl_uint i = 0; i < n; i++) {
        char name[256];
        clGetPlatformInfo(p[i], CL_PLATFORM_NAME, 256, name, NULL);
        if (strstr(name, "OpenCL Graphics")) { plat = p[i]; break; }
    }
    
    auto pfn_clSetKernelArgMemPointerINTEL = (cl_int (*)(cl_kernel, cl_uint, const void*))
        clGetExtensionFunctionAddressForPlatform(plat, "clSetKernelArgMemPointerINTEL");
    auto pfn_clDeviceMemAllocINTEL = (void* (*)(cl_context, cl_device_id, const cl_mem_properties_intel*, size_t, cl_uint, cl_int*))
        clGetExtensionFunctionAddressForPlatform(plat, "clDeviceMemAllocINTEL");
    auto pfn_clMemFreeINTEL = (cl_int (*)(cl_context, void*))
        clGetExtensionFunctionAddressForPlatform(plat, "clMemFreeINTEL");
    
    if (!pfn_clSetKernelArgMemPointerINTEL || !pfn_clDeviceMemAllocINTEL || !pfn_clMemFreeINTEL) {
        printf("USM functions not available\n");
        return 1;
    }
    printf("USM functions loaded\n");
    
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
    
    // Allocate USM host memory via OpenCL
    const int nrows = 4096, ncols = 4096;
    const int nblocks = ncols / 32;
    size_t wgt_size = nrows * ncols / 2;
    size_t wd_size = nrows * nblocks * sizeof(uint16_t);
    size_t act_size = ncols;
    size_t ds_size = nblocks * sizeof(uint32_t);
    size_t out_size = nrows * sizeof(float);
    
    unsigned char* d_wgt = (unsigned char*)pfn_clDeviceMemAllocINTEL(ctx, dev, nullptr, wgt_size, 0, &err);
    uint16_t* d_wd = (uint16_t*)pfn_clDeviceMemAllocINTEL(ctx, dev, nullptr, wd_size, 0, &err);
    char* d_act = (char*)pfn_clDeviceMemAllocINTEL(ctx, dev, nullptr, act_size, 0, &err);
    uint32_t* d_ds = (uint32_t*)pfn_clDeviceMemAllocINTEL(ctx, dev, nullptr, ds_size, 0, &err);
    float* d_out = (float*)pfn_clDeviceMemAllocINTEL(ctx, dev, nullptr, out_size, 0, &err);
    
    // Initialize
    for (size_t i = 0; i < wgt_size; i++) d_wgt[i] = rand() % 256;
    for (size_t i = 0; i < nrows * nblocks; i++) d_wd[i] = 0x3C00;
    for (int i = 0; i < ncols; i++) d_act[i] = (char)((i * 7 + 13) % 256);
    for (int b = 0; b < nblocks; b++) d_ds[b] = 0x3C00 | (0x3C00u << 16);
    
    cl_kernel k = clCreateKernel(prog, "q4_0_gemv_dotacc", &err);
    pfn_clSetKernelArgMemPointerINTEL(k, 0, d_wgt);
    pfn_clSetKernelArgMemPointerINTEL(k, 1, d_wd);
    pfn_clSetKernelArgMemPointerINTEL(k, 2, d_act);
    pfn_clSetKernelArgMemPointerINTEL(k, 3, d_ds);
    pfn_clSetKernelArgMemPointerINTEL(k, 4, d_out);
    clSetKernelArg(k, 5, sizeof(int), (int[]){ncols});
    clSetKernelArg(k, 6, sizeof(int), (int[]){nrows});
    
    size_t g = ((nrows+63)/64)*64, l = 64;
    clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(q);
    
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; i++)
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(q);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count() / 100;
    double gb = (double)(nrows*ncols/2 + ncols) / 1e6;
    printf("OpenCL USM dotacc %dx%d: %.3f ms, %.1f GB/s\n", nrows, ncols, ms, gb/ms);
    
    clReleaseKernel(k);
    pfn_clMemFreeINTEL(ctx, d_wgt);
    pfn_clMemFreeINTEL(ctx, d_wd);
    pfn_clMemFreeINTEL(ctx, d_act);
    pfn_clMemFreeINTEL(ctx, d_ds);
    pfn_clMemFreeINTEL(ctx, d_out);
    clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
    printf("Done\n");
    return 0;
}
