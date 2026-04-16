// Precise calibration test for OpenCL DPAS builtins
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *src = R"(

// Test with known unique values to trace the mapping
__attribute__((reqd_sub_group_size(8)))
__kernel void test_unique(__global int* output) {
    uint lid = get_sub_group_local_id();  // 0..7
    
    // A: lane i provides uint with 4 bytes: {i*4, i*4+1, i*4+2, i*4+3}
    // lane 0: {0,1,2,3}, lane 1: {4,5,6,7}, ..., lane 7: {28,29,30,31}
    uchar ab[4] = {(uchar)(lid*4+1), (uchar)(lid*4+2), (uchar)(lid*4+3), (uchar)(lid*4+4)};
    uint a_val = *((uint*)ab);
    
    // B: each lane provides 8 int32 for its column
    // All columns have the same simple pattern: 
    // B[lane].s0 = {1,0,0,0}, B[lane].s1 = {0,1,0,0}, etc.
    int8 b_val = (int8)(0);
    b_val.s0 = 0x00000001;  // {1,0,0,0}
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 4 + 0] = result.s0;
    output[lid * 4 + 1] = result.s1;
    output[lid * 4 + 2] = (int)a_val;
    output[lid * 4 + 3] = b_val.s0;
}

// Test: B only at lane 0, all A = 1
__attribute__((reqd_sub_group_size(8)))
__kernel void test_b_only_lane0(__global int* output) {
    uint lid = get_sub_group_local_id();
    
    uint a_val = 0x01010101;  // all 1s
    
    int8 b_val = (int8)(0);
    if (lid == 0) {
        // Column 0: first int32 has {1,0,0,0}, rest 0
        b_val.s0 = 0x00000001;
    }
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Test: vary which int32 in B has data
__attribute__((reqd_sub_group_size(8)))
__kernel void test_b_position(__global int* output, uint b_pos) {
    uint lid = get_sub_group_local_id();
    
    uint a_val = 0x01010101;
    
    int8 b_val = (int8)(0);
    if (lid == 0) {
        ((int*)&b_val)[b_pos] = 0x01010101;  // Set one int32 to all-1s
    }
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Test: use the NON-SPLIT variant with sg8
// int8 intel_sub_group_u8_i8_matrix_mad_k32(uint8 a, int8 b, int8 acc)
// M=8 (8 rows of A per thread), K=32, N=8
__attribute__((reqd_sub_group_size(8)))
__kernel void test_nosplit_known(__global int* output) {
    uint lid = get_sub_group_local_id();
    
    // A: 8 rows per thread. Row 0 has real data, rows 1-7 are zero.
    uint8 a_val = (uint8)(0);
    a_val.s0 = 0x01010101;  // Row 0: all 1s
    
    // B: column for this thread, all 1s in first int32
    int8 b_val = (int8)(0);
    b_val.s0 = 0x01010101;
    
    int8 acc = (int8)(0);
    int8 result = intel_sub_group_u8_i8_matrix_mad_k32(a_val, b_val, acc);
    
    // Each thread gets 8 values (8 rows × 1 column)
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
    printf("✓ Compiled\n\n");
    
    // Test 1: unique values
    {
        cl_kernel k = clCreateKernel(prog, "test_unique", &err);
        cl_mem out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 128, NULL, &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &out);
        size_t g=8, l=8;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        int res[32];
        clEnqueueReadBuffer(q, out, CL_TRUE, 0, 128, res, 0, NULL, NULL);
        printf("test_unique (A={lid*4+1..+4}, B.s0=0x00000001 at all lanes):\n");
        for (int i = 0; i < 8; i++)
            printf("  lane %d: result=[%d,%d] a=0x%08X b.s0=0x%08X\n",
                   i, res[i*4], res[i*4+1], res[i*4+2], res[i*4+3]);
        clReleaseMemObject(out); clReleaseKernel(k);
    }
    
    // Test 2: B only at lane 0
    {
        cl_kernel k = clCreateKernel(prog, "test_b_only_lane0", &err);
        cl_mem out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 64, NULL, &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &out);
        size_t g=8, l=8;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        int res[16];
        clEnqueueReadBuffer(q, out, CL_TRUE, 0, 64, res, 0, NULL, NULL);
        printf("\ntest_b_only_lane0 (A=1, B.s0=0x01 at lane 0 only):\n");
        for (int i = 0; i < 8; i++)
            printf("  lane %d: [%d, %d]\n", i, res[i*2], res[i*2+1]);
        clReleaseMemObject(out); clReleaseKernel(k);
    }
    
    // Test 3: B position scan
    {
        printf("\ntest_b_position (A=1, B has 0x01010101 at position X, lane 0 only):\n");
        for (uint pos = 0; pos < 8; pos++) {
            cl_kernel k = clCreateKernel(prog, "test_b_position", &err);
            cl_mem out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 64, NULL, &err);
            clSetKernelArg(k, 0, sizeof(cl_mem), &out);
            clSetKernelArg(k, 1, sizeof(uint), &pos);
            size_t g=8, l=8;
            clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
            clFinish(q);
            int res[16];
            clEnqueueReadBuffer(q, out, CL_TRUE, 0, 64, res, 0, NULL, NULL);
            printf("  B.s%d: col0=%d col1=%d col2=%d col3=%d col4=%d col5=%d col6=%d col7=%d\n",
                   pos, res[0], res[2], res[4], res[6], res[8], res[10], res[12], res[14]);
            clReleaseMemObject(out); clReleaseKernel(k);
        }
    }
    
    // Test 4: non-split
    {
        cl_kernel k = clCreateKernel(prog, "test_nosplit_known", &err);
        cl_mem out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 256, NULL, &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &out);
        size_t g=8, l=8;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        int res[64];
        clEnqueueReadBuffer(q, out, CL_TRUE, 0, 256, res, 0, NULL, NULL);
        printf("\ntest_nosplit (A row0=1, B.s0=1, M=8):\n");
        for (int col = 0; col < 8; col++) {
            printf("  col %d:", col);
            for (int row = 0; row < 8; row++)
                printf(" %d", res[col*8+row]);
            printf("\n");
        }
        clReleaseMemObject(out); clReleaseKernel(k);
    }
    
    clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
