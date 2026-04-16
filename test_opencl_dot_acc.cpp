// OpenCL dot_acc_sat_4x8packed benchmark vs scalar
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

const char *src = R"(

__kernel void gemv_scalar(
    __global const uint* a,  // packed uint8 per uint32
    __global const uint* b,
    __global uint* out,
    int n
) {
    int gid = get_global_id(0);
    uint sum = 0;
    for (int i = 0; i < n; i++) {
        uint av = a[i];
        uint bv = b[gid * n + i];
        // Scalar dp4a
        sum += ((av >> 0) & 0xFF) * ((bv >> 0) & 0xFF);
        sum += ((av >> 8) & 0xFF) * ((bv >> 8) & 0xFF);
        sum += ((av >> 16) & 0xFF) * ((bv >> 16) & 0xFF);
        sum += ((av >> 24) & 0xFF) * ((bv >> 24) & 0xFF);
    }
    out[gid] = sum;
}

__kernel void gemv_dot_acc(
    __global const uint* a,
    __global const uint* b,
    __global uint* out,
    int n
) {
    int gid = get_global_id(0);
    uint sum = 0;
    for (int i = 0; i < n; i++) {
        sum = dot_acc_sat_4x8packed_uu_uint(a[i], b[gid * n + i], sum);
    }
    out[gid] = sum;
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
    if (!dev) { printf("No Intel GPU\n"); return 1; }
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, dname, NULL);
    printf("Device: %s\n", dname);
    
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, 0, &err);
    
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[16384];
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 16384, log, NULL);
        printf("Build failed:\n%s\n", log);
        return 1;
    }
    printf("Compiled\n\n");
    
    const int NROWS = 4096;
    const int K = 4096;  // in terms of packed uint32s = 4096 uint8s / 4 = 1024
    const int n = K / 4;
    
    uint32_t *a = new uint32_t[n];
    uint32_t *b = new uint32_t[NROWS * n];
    for (int i = 0; i < n; i++) a[i] = 0x01010101;
    for (int i = 0; i < NROWS * n; i++) b[i] = 0x01010101;
    
    cl_mem a_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * 4, a, &err);
    cl_mem b_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, NROWS * n * 4, b, &err);
    cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, NROWS * 4, NULL, &err);
    
    auto bench = [&](const char* name, const char* kname, int iters) {
        cl_kernel k = clCreateKernel(prog, kname, &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &a_buf);
        clSetKernelArg(k, 1, sizeof(cl_mem), &b_buf);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out_buf);
        clSetKernelArg(k, 3, sizeof(int), &n);
        
        size_t g = ((NROWS + 63) / 64) * 64, l = 64;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++)
            clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        auto t1 = std::chrono::high_resolution_clock::now();
        
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double gflops = (2.0 * NROWS * K) / (ms * 1e6);
        double gb = (double)(NROWS * K + K) / 1e9;
        double gbs = gb / (ms / 1e3);
        printf("%s: %.3f ms, %.1f GFLOP/s, %.1f GB/s\n", name, ms, gflops, gbs);
        
        clReleaseKernel(k);
    };
    
    bench("scalar", "gemv_scalar", 50);
    bench("dot_acc", "gemv_dot_acc", 50);
    
    delete[] a;
    delete[] b;
    clReleaseMemObject(a_buf);
    clReleaseMemObject(b_buf);
    clReleaseMemObject(out_buf);
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    return 0;
}
