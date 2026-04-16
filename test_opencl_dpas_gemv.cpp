// OpenCL dp4a GEMV benchmark — compare OpenCL C vs SYCL performance

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <sycl/sycl.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>

static float half_to_float(uint16_t h) {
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

__kernel void dp4a_gemv(
    __global const uchar* act_q8,
    __global const uint*  act_ds,
    __global const uchar* wgt_qs,
    __global const ushort* wgt_d,
    __global float*       output,
    const int K,
    const int nrows
) {
    int col = get_global_id(0);
    if (col >= nrows) return;
    
    int nblocks = K / 32;
    __global const uchar* my_qs = wgt_qs + col * (K / 2);
    __global const ushort* my_d  = wgt_d  + col * nblocks;
    
    float acc = 0.0f;
    for (int b = 0; b < nblocks; b++) {
        uint ds = act_ds[b];
        float d_a = h2f(ds & 0xFFFF);
        float sum_a = h2f((ds >> 16) & 0xFFFF);
        
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            uchar bv = my_qs[b * 16 + j];
            int lo = (int)(bv & 0xF) - 8;
            int hi = (int)((bv >> 4) & 0xF) - 8;
            isum += lo * (int)act_q8[b * 32 + j * 2];
            isum += hi * (int)act_q8[b * 32 + j * 2 + 1];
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
    printf("✓ Compiled\n");
    
    // Correctness test
    {
        const int NCOLS = 512, NROWS = 256;
        int nblocks = NCOLS / 32;
        std::vector<uint8_t> act(NCOLS), wgt(NROWS * NCOLS / 2);
        std::vector<uint32_t> ds(nblocks);
        std::vector<uint16_t> wd(NROWS * nblocks, 0x3C00);
        for (int i = 0; i < NCOLS; i++) act[i] = (uint8_t)(i * 7 + 13);
        for (auto &v : wgt) v = (uint8_t)(rand() % 256);
        for (int b = 0; b < nblocks; b++) {
            float s = 0;
            for (int k = 0; k < 32; k++) s += (float)(int8_t)act[b*32+k];
            uint16_t sh_bits; sycl::half sh(s); memcpy(&sh_bits, &sh, 2);
            ds[b] = 0x3C00 | ((uint32_t)sh_bits << 16);
        }
        
        cl_mem d_act = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, NCOLS, act.data(), &err);
        cl_mem d_ds = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, nblocks*4, ds.data(), &err);
        cl_mem d_wgt = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wgt.size(), wgt.data(), &err);
        cl_mem d_wd = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wd.size()*2, wd.data(), &err);
        cl_mem d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, NROWS*4, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "dp4a_gemv", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &d_act);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_ds);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_wgt);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_wd);
        clSetKernelArg(k, 4, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 5, sizeof(int), (int[]){NCOLS});
        clSetKernelArg(k, 6, sizeof(int), (int[]){NROWS});
        
        size_t g = ((NROWS+63)/64)*64, l = 64;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        
        std::vector<float> res(NROWS);
        clEnqueueReadBuffer(q, d_out, CL_TRUE, 0, NROWS*4, res.data(), 0, NULL, NULL);
        
        // Compute reference
        float maxerr = 0;
        for (int r = 0; r < NROWS; r++) {
            float ref = 0;
            for (int b = 0; b < nblocks; b++) {
                uint32_t dsv = ds[b];
                float d_a = half_to_float(dsv & 0xFFFF);
                float sum_a = half_to_float((dsv >> 16) & 0xFFFF);
                int isum = 0;
                for (int j = 0; j < 16; j++) {
                    uint8_t bv = wgt[r * (NCOLS/2) + b * 16 + j];
                    int lo = (int)(bv & 0xF) - 8;
                    int hi = (int)((bv >> 4) & 0xF) - 8;
                    isum += lo * (int8_t)act[b*32+j*2];
                    isum += hi * (int8_t)act[b*32+j*2+1];
                }
                float d_w = half_to_float(wd[r * nblocks + b]);
                ref += d_w * ((float)isum * d_a - 8.0f * sum_a);
            }
            float d = ref - res[r]; if (d < 0) d = -d; if (d > maxerr) maxerr = d;
        }
        printf("Correctness (256×512): max_err=%.6f %s\n", maxerr, maxerr < 0.01 ? "PASS" : "FAIL");
        
        clReleaseMemObject(d_act); clReleaseMemObject(d_ds);
        clReleaseMemObject(d_wgt); clReleaseMemObject(d_wd);
        clReleaseMemObject(d_out); clReleaseKernel(k);
    }
    
    // Benchmark
    printf("\nOpenCL dp4a GEMV benchmarks:\n");
    auto bench = [&](int nrows, int ncols, int iters) {
        int nblocks = ncols / 32;
        std::vector<uint8_t> act(ncols), wgt(nrows * ncols / 2);
        std::vector<uint32_t> ds(nblocks);
        std::vector<uint16_t> wd(nrows * nblocks, 0x3C00);
        for (auto &v : act) v = rand() % 256;
        for (auto &v : wgt) v = rand() % 256;
        for (int b = 0; b < nblocks; b++) {
            float s = 0;
            for (int k = 0; k < 32; k++) s += (float)(int8_t)act[b*32+k];
            uint16_t sh_bits; sycl::half sh(s); memcpy(&sh_bits, &sh, 2);
            ds[b] = 0x3C00 | ((uint32_t)sh_bits << 16);
        }
        
        cl_mem d_act = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, ncols, act.data(), &err);
        cl_mem d_ds = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, nblocks*4, ds.data(), &err);
        cl_mem d_wgt = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wgt.size(), wgt.data(), &err);
        cl_mem d_wd = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wd.size()*2, wd.data(), &err);
        cl_mem d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, nrows*4, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "dp4a_gemv", &err);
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
        printf("  %d×%d: %.3f ms, %.1f GB/s\n", nrows, ncols, ms, gb/ms);
        
        clReleaseMemObject(d_act); clReleaseMemObject(d_ds);
        clReleaseMemObject(d_wgt); clReleaseMemObject(d_wd);
        clReleaseMemObject(d_out); clReleaseKernel(k);
    };
    
    bench(4096, 4096, 100);
    bench(4608, 4096, 100);
    
    clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
