// OpenCL DPAS test with subgroup size 16
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *src = R"(

__attribute__((reqd_sub_group_size(16)))
__kernel void test_dpas_sg16_split(
    __global const uchar* activation,
    __global const int*   weights,
    __global int*         output
) {
    uint lid = get_sub_group_local_id();
    
    uint a_val = *((__global uint*)(activation + lid * 4));
    int8 b_val = *((__global int8*)(weights + lid * 8));
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

__attribute__((reqd_sub_group_size(16)))
__kernel void test_dpas_sg16_nosplit(
    __global const uchar* activation,
    __global const int*   weights,
    __global int*         output
) {
    uint lid = get_sub_group_local_id();
    
    uint8 a_val = (uint8)(0);
    a_val.s0 = *((__global uint*)(activation + lid * 4));
    
    int8 b_val = *((__global int8*)(weights + lid * 8));
    int8 acc = (int8)(0);
    
    int8 result = intel_sub_group_u8_i8_matrix_mad_k32(a_val, b_val, acc);
    
    for (int i = 0; i < 8; i++)
        output[lid * 8 + i] = result[i];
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
    
    int8_t act[64];
    for (int i = 0; i < 64; i++) act[i] = 1;
    
    int32_t wgt[128];
    memset(wgt, 0, sizeof(wgt));
    for (int g = 0; g < 8; g++) {
        for (int c = 0; c < 16; c++) {
            ((int8_t*)&wgt[c * 8 + g])[0] = 1;
            ((int8_t*)&wgt[c * 8 + g])[1] = 1;
            ((int8_t*)&wgt[c * 8 + g])[2] = 1;
            ((int8_t*)&wgt[c * 8 + g])[3] = 1;
        }
    }
    
    // Test split with sg=16
    {
        printf("=== split sg=16 ===\n");
        cl_mem act_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 64, act, &err);
        cl_mem wgt_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 512, wgt, &err);
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 128, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "test_dpas_sg16_split", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &act_buf);
        clSetKernelArg(k, 1, sizeof(cl_mem), &wgt_buf);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out_buf);
        
        size_t g=16, l=16;
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            printf("Launch failed: %d\n", err);
        } else {
            clFinish(q);
            int res[32];
            clEnqueueReadBuffer(q, out_buf, CL_TRUE, 0, 128, res, 0, NULL, NULL);
            for (int i = 0; i < 16; i++)
                printf("  col %d: row0=%d, row1=%d\n", i, res[i*2], res[i*2+1]);
        }
        clReleaseMemObject(act_buf);
        clReleaseMemObject(wgt_buf);
        clReleaseMemObject(out_buf);
        clReleaseKernel(k);
    }
    
    // Test non-split with sg=16
    {
        printf("\n=== non-split sg=16 ===\n");
        cl_mem act_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 64, act, &err);
        cl_mem wgt_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 512, wgt, &err);
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 512, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "test_dpas_sg16_nosplit", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &act_buf);
        clSetKernelArg(k, 1, sizeof(cl_mem), &wgt_buf);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out_buf);
        
        size_t g=16, l=16;
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            printf("Launch failed: %d\n", err);
        } else {
            clFinish(q);
            int res[128];
            clEnqueueReadBuffer(q, out_buf, CL_TRUE, 0, 512, res, 0, NULL, NULL);
            for (int col = 0; col < 16; col++) {
                printf("  col %d:", col);
                for (int row = 0; row < 8; row++)
                    printf(" %d", res[col * 8 + row]);
                printf("\n");
            }
        }
        clReleaseMemObject(act_buf);
        clReleaseMemObject(wgt_buf);
        clReleaseMemObject(out_buf);
        clReleaseKernel(k);
    }
    
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
