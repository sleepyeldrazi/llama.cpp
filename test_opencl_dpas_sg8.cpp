// OpenCL DPAS GEMV test with CORRECT subgroup size 8
// The spec says: "N must be equal to 8. The only supported subgroup size is 8."
// With subgroup_size=8:
//   - A: M=2 rows × K=32 cols, each subgroup provides 1 row
//   - B: K=32 × N=8, each thread provides 1 column as int8 (8 int32 VNNI-packed)
//   - C: M=2 × N=8, each thread gets 1 column of 2 int32 values → int2
//
// For GEMV (M=1): we use M=2 split variant, feed real data in row 0, zeros in row 1

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *src = R"(

__attribute__((reqd_sub_group_size(8)))
__kernel void test_dpas_sg8(
    __global const uchar* activation,  // 32 int8 values (K=32)
    __global const int*   weights,     // 8 cols × 8 VNNI-int32 per col = 64 int32
    __global int*         output       // 2 × 8 = 16 int32 (M=2, N=8)
) {
    uint lid = get_sub_group_local_id();  // 0..7
    
    // A: M=2 (split), K=32. Each subgroup provides 1 row (M/2=1).
    // Each thread provides K/subgroup_size = 32/8 = 4 int8 values → 1 uint
    uint a_val = *((__global uint*)(activation + lid * 4));
    
    // B: K=32, N=8. Each thread provides 1 column of N.
    // Column has K=32 int8 values packed as int8 (8 int32, VNNI packed)
    // VNNI: 4 consecutive K values per int32 → 32/4 = 8 int32 per column
    int8 b_val = *((__global int8*)(weights + lid * 8));  // 8 int32 for this column
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    // result: 2 int32 per thread (M=2 rows, N=8 columns, 1 column per thread)
    // Row 0: real activation × weights
    // Row 1: from the OTHER cooperating subgroup
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Non-split variant with subgroup_size=8
__attribute__((reqd_sub_group_size(8)))
__kernel void test_dpas_nosplit_sg8(
    __global const uchar* activation,
    __global const int*   weights,
    __global int*         output
) {
    uint lid = get_sub_group_local_id();  // 0..7
    
    // Non-split: each thread provides full M rows of A
    // For M=1: uint a → 1 row × K=32, each thread provides 4 int8 → 1 uint
    // But the non-split builtin is:
    //   int8 intel_sub_group_u8_i8_matrix_mad_k32(uint8 a, int8 b, int8 acc)
    //   where a: uint8 = 8 uint32 per thread → 8 rows × 32 cols? 
    //   That's too much for M=1...
    //
    // For M=1 with non-split, we'd use:
    //   int? intel_sub_group_u8_i8_matrix_mad_k32(uint a, int8 b, int? acc)
    // But the return type determines M. There's no M=1 variant.
    // Minimum M for non-split is 8 (returns int8).
    
    // Let's test M=8 (full 8 rows of output):
    uint8 a_val = (uint8)(0);
    // Row 0: real activation data, rows 1-7: zeros
    a_val.s0 = *((__global uint*)(activation + lid * 4));
    // rows 1-7 are 0
    
    int8 b_val = *((__global int8*)(weights + lid * 8));
    int8 acc = (int8)(0);
    
    int8 result = intel_sub_group_u8_i8_matrix_mad_k32(a_val, b_val, acc);
    
    // Output: 8 rows × 8 columns, each thread gets 8 values (1 column)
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
    printf("✓ Compiled\n\n");
    
    // Test split variant with sg8
    {
        printf("=== test_dpas_sg8 (split, sg=8) ===\n");
        
        // Create activation: 32 int8 values, all 1s
        int8_t act[32];
        for (int i = 0; i < 32; i++) act[i] = 1;
        
        // Create weights: 8 columns × 8 VNNI-int32 per column = 64 int32
        // Column c, VNNI group g (k/4): 4 int8 values
        // All weights = 1 for column 0, 0 for others
        int32_t wgt[64];
        memset(wgt, 0, sizeof(wgt));
        for (int g = 0; g < 8; g++) {
            ((int8_t*)&wgt[0 * 8 + g])[0] = 1;
            ((int8_t*)&wgt[0 * 8 + g])[1] = 1;
            ((int8_t*)&wgt[0 * 8 + g])[2] = 1;
            ((int8_t*)&wgt[0 * 8 + g])[3] = 1;
        }
        // Expected for column 0: C = sum(act * wgt) = 32 * 1 * 1 = 32
        
        cl_mem act_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 32, act, &err);
        cl_mem wgt_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 256, wgt, &err);
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 64, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "test_dpas_sg8", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &act_buf);
        clSetKernelArg(k, 1, sizeof(cl_mem), &wgt_buf);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out_buf);
        
        size_t g=8, l=8;
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            printf("✗ Launch failed: %d\n", err);
        } else {
            clFinish(q);
            int res[16];
            clEnqueueReadBuffer(q, out_buf, CL_TRUE, 0, 64, res, 0, NULL, NULL);
            
            // Each thread (0..7) has 2 results: [row0, row1]
            for (int i = 0; i < 8; i++)
                printf("  col %d: row0=%d, row1=%d\n", i, res[i*2], res[i*2+1]);
        }
        clReleaseMemObject(act_buf);
        clReleaseMemObject(wgt_buf);
        clReleaseMemObject(out_buf);
        clReleaseKernel(k);
    }
    
    // Test non-split variant with sg8
    {
        printf("\n=== test_dpas_nosplit_sg8 (non-split, M=8, sg=8) ===\n");
        
        int8_t act[32];
        for (int i = 0; i < 32; i++) act[i] = 1;
        
        int32_t wgt[64];
        memset(wgt, 0, sizeof(wgt));
        for (int g = 0; g < 8; g++) {
            ((int8_t*)&wgt[0 * 8 + g])[0] = 1;
            ((int8_t*)&wgt[0 * 8 + g])[1] = 1;
            ((int8_t*)&wgt[0 * 8 + g])[2] = 1;
            ((int8_t*)&wgt[0 * 8 + g])[3] = 1;
        }
        
        cl_mem act_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 32, act, &err);
        cl_mem wgt_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 256, wgt, &err);
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 256, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "test_dpas_nosplit_sg8", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &act_buf);
        clSetKernelArg(k, 1, sizeof(cl_mem), &wgt_buf);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out_buf);
        
        size_t g=8, l=8;
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            printf("✗ Launch failed: %d\n", err);
        } else {
            clFinish(q);
            int res[64];
            clEnqueueReadBuffer(q, out_buf, CL_TRUE, 0, 256, res, 0, NULL, NULL);
            
            // Each thread (0..7) has 8 results (1 column × 8 rows)
            for (int col = 0; col < 8; col++) {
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
