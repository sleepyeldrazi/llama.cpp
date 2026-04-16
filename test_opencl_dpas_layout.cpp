// Definitive OpenCL DPAS data layout test
// Uses simple traceable values to understand the split builtin mapping

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>

const char *src = R"(
// Test: each lane provides a_val with unique bytes so we can trace
// Lane i: a_val = {i*4, i*4+1, i*4+2, i*4+3} as uint8
// B: all zeros except specific positions

__kernel void test_lane_mapping(__global int* output) {
    uint lid = get_sub_group_local_id();
    
    // A: each lane provides 4 unique int8 values
    // lane 0: {0, 1, 2, 3}, lane 1: {4, 5, 6, 7}, ..., lane 15: {60, 61, 62, 63}
    uchar a_bytes[4] = {(uchar)(lid*4), (uchar)(lid*4+1), (uchar)(lid*4+2), (uchar)(lid*4+3)};
    uint a_val = *((uint*)a_bytes);
    
    // B: all lanes pass zero
    int8 b_val = (int8)(0);
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Test: B has specific non-zero value in each lane
__kernel void test_b_mapping(__global int* output) {
    uint lid = get_sub_group_local_id();
    
    // A: all 1s
    uint a_val = 0x01010101;
    
    // B: each lane provides int8 with unique values
    // lane i: b_val = {i, i, i, i, i, i, i, i} as int32
    int8 b_val = (int8)(0);
    b_val.s0 = (int)(lid | (lid << 8) | (lid << 16) | (lid << 24));
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Test: Only one lane has non-zero B
__kernel void test_single_b(__global int* output, uint b_lane) {
    uint lid = get_sub_group_local_id();
    
    // A: all 1s
    uint a_val = 0x01010101;
    
    // B: only specified lane has non-zero
    int8 b_val = (int8)(0);
    if (lid == b_lane) {
        b_val.s0 = 0x01010101;  // 4 bytes of value 1
        b_val.s1 = 0x02020202;  // 4 bytes of value 2
        b_val.s2 = 0x03030303;
        b_val.s3 = 0x04040404;
        b_val.s4 = 0x05050505;
        b_val.s5 = 0x06060606;
        b_val.s6 = 0x07070707;
        b_val.s7 = 0x08080808;
    }
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Test: specific known pattern
__kernel void test_known_pattern(__global int* output) {
    uint lid = get_sub_group_local_id();
    
    // A: lane i provides value i in all 4 bytes
    uint a_val = (uint)lid | ((uint)lid << 8) | ((uint)lid << 16) | ((uint)lid << 24);
    
    // B: lane 0 has 1s in s0, rest zero
    int8 b_val = (int8)(0);
    if (lid == 0) {
        b_val.s0 = 0x01010101;
    }
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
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

void run_kernel(cl_context ctx, cl_command_queue q, cl_program prog, 
                const char *name, int int_arg, int int_arg_val) {
    cl_int err;
    cl_kernel k = clCreateKernel(prog, name, &err);
    if (err != CL_SUCCESS) {
        printf("✗ %s: create failed (%d)\n", name, err);
        return;
    }
    
    cl_mem out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 128, NULL, &err);
    clSetKernelArg(k, 0, sizeof(cl_mem), &out);
    if (int_arg) clSetKernelArg(k, int_arg, sizeof(int), &int_arg_val);
    
    size_t g=16, l=16;
    err = clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        printf("✗ %s: launch failed (%d)\n", name, err);
    } else {
        clFinish(q);
        int res[32];
        clEnqueueReadBuffer(q, out, CL_TRUE, 0, 128, res, 0, NULL, NULL);
        printf("%s:\n", name);
        int any_nonzero = 0;
        for (int i = 0; i < 16; i++) {
            if (res[i*2] != 0 || res[i*2+1] != 0) {
                printf("  lane %2d: [%d, %d]  ← NON-ZERO\n", i, res[i*2], res[i*2+1]);
                any_nonzero = 1;
            }
        }
        if (!any_nonzero) printf("  all zeros\n");
    }
    clReleaseMemObject(out);
    clReleaseKernel(k);
}

int main() {
    cl_device_id dev = find_gpu();
    if (!dev) { printf("No Intel GPU\n"); return 1; }
    
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, dname, NULL);
    printf("Device: %s\n\n", dname);
    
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
    
    // Test 1: All A unique, B=0 → should give 0
    run_kernel(ctx, q, prog, "test_lane_mapping", 0, 0);
    
    // Test 2: A=1, B has lane-specific values
    run_kernel(ctx, q, prog, "test_b_mapping", 0, 0);
    
    // Test 3: A=1, B only at specific lanes
    for (int lane = 0; lane < 16; lane++)
        run_kernel(ctx, q, prog, "test_single_b", 1, lane);
    
    // Test 4: A=i×4, B=1 only at lane 0
    run_kernel(ctx, q, prog, "test_known_pattern", 0, 0);
    
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
