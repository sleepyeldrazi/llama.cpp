// OpenCL DPAS test — uses intel_sub_group builtins on Intel Arc A770 GPU
// Confirmed: GPU has cl_intel_subgroup_matrix_multiply_accumulate

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *kernel_source = R"(
// Intel DPAS builtins for INT8 matrix multiply
// From cl_intel_subgroup_matrix_multiply_accumulate spec:

// For SIMD16 (Arc A770 sub_group_size=16):
// int2 intel_sub_group_u8_i8_split_matrix_mad_k32(uint a, int8 b, int2 acc)
//   - a: each thread provides 1 uint (4 x int8 activation values)
//   - b: each thread provides... wait, int8 = 8 int32? That's 32 bytes per thread
//   - No, for the "split" variant, the B matrix is distributed differently

// Actually from the spec more carefully:
// For the non-split variant (needs SIMD8):
//   int8 intel_sub_group_u8_i8_matrix_mad_k32(uint8 a, int8 b, int8 acc)
//
// For the split variant (for SIMD16):
//   int2 intel_sub_group_u8_i8_split_matrix_mad_k32(uint a, int8 b, int2 acc)
//   where:
//     a: uint (4 int8 values from activation, one per thread)
//     b: int8 (8 int32, each packing 4 int8 VNNI weight values)
//        → but how does each thread get a different int8?
//        → This must be a sub-group collective: the hardware broadcasts
//
// Let me just try the simple variant first.

__kernel void test1_simple_dpas(__global int* output) {
    uint sgid = get_sub_group_id();
    uint lid = get_sub_group_local_id();
    
    // Simplest test: each thread has one uint of activation data
    // and we try the split matrix multiply
    uint a = (uint)(lid + 1);  // Each thread: simple test value
    
    // B matrix: 8 int32, each packing 4 int8 values
    int8 b = (int8)(0);
    b.s0 = 1; b.s1 = 0; b.s2 = 0; b.s3 = 0;
    b.s4 = 0; b.s5 = 0; b.s6 = 0; b.s7 = 0;
    
    int2 acc = (int2)(0);
    
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a, b, acc);
    
    if (lid == 0) {
        output[sgid * 2 + 0] = result.s0;
        output[sgid * 2 + 1] = result.s1;
    }
}

// Test with actual activation and weight data
__kernel void test2_dpas_gemv(
    __global const uchar* activation,  // 32 int8 values
    __global const int*   weights,     // 8 int32 VNNI-packed (8 cols × 32K)
    __global int*         output       // 8 int32 results
) {
    uint lid = get_sub_group_local_id();
    uint sgid = get_sub_group_id();
    
    // Each thread loads 4 activation values packed into uint
    // 16 threads × 4 values = 64 values, but K=32
    // For split variant with SIMD16: 16 threads, K=32
    // Each thread provides 2 values? Or the hardware handles the split?
    
    // From spec: for split_matrix_mad_k32 with SIMD16:
    //   Each thread provides uint a (4 int8)
    //   16 threads × 4 = 64 K values
    //   But K=32... so maybe only 8 threads contribute?
    //   Or the "split" means 2x accumulation
    
    // Let's try: each thread loads 4 bytes from activation
    uint a = 0;
    if (lid < 8) {
        a = *((__global uint*)(activation + lid * 4));
    }
    
    // B: 8 int32 VNNI values — all threads need all 8
    // But each thread provides one int8 (8 int32)?
    // This is confusing. Let me try a different approach.
    
    // Actually, re-reading the spec:
    // For split variant, the B operand is split across pairs of lanes
    // Lanes 0&1 share B column 0, lanes 2&3 share B column 1, etc.
    // So with 16 lanes: 8 pairs → 8 output columns
    
    // Each pair of lanes (2i, 2i+1) contributes to output column i
    // Lane 2i provides the "even" K half, lane 2i+1 the "odd" K half
    
    // For our case: 8 output columns, K=32, SIMD16
    // Each thread loads its portion of activation (K/16 = 2 int8 values... packed into uint with padding)
    
    // This is getting complex. Let me just load data and call the builtin.
    
    // Load activation: 32 bytes / 16 threads = 2 bytes per thread
    // Pack into uint (pad with zeros for the other 2 bytes)
    ushort a_short = *((__global ushort*)(activation + lid * 2));
    uint a_val = (uint)a_short;  // zero-extended
    
    // Load weights: need all 8 int32 VNNI values
    // Each thread loads from the weights array
    int8 b_val = (int8)(0);
    if (lid < 8) {
        b_val.s0 = weights[lid];  // Each thread loads one column
    }
    // Broadcast b across subgroup via shuffle
    // Actually for the builtin, b is sub-group collective
    // All threads must call with the same b value? Or different?
    
    // Try: each thread calls with its own portion
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    if (lid < 8) {
        output[lid] = result.s0;
    }
}

// Test 3: Use the non-split variant (may need reqd_sub_group_size(8))
__attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void test3_dpas_nosplit(
    __global const uchar* activation,
    __global const int*   weights,
    __global int*         output
) {
    uint lid = get_sub_group_local_id();
    
    // uint8 a: each thread provides 8 uint32 = 32 bytes
    // With 8 threads: 8 × 32 = 256 bytes total for A
    // But we only have 32 bytes of activation...
    // Each thread packs 4 activation values into each uint
    // 8 uints × 4 values = 32 values per thread
    // 8 threads × 32 values = 256 total... still too many
    
    // Hmm, the non-split variant with SIMD8:
    //   int8 result = intel_sub_group_u8_i8_matrix_mad_k32(uint8 a, int8 b, int8 acc)
    //   a: uint8 = 8 uint32 per thread, each packing 4 int8 = 32 int8 per thread
    //   With 8 threads: 8 × 32 = 256 total activation values
    //   K=32, so 256/32 = 8 rows? But we have M=1...
    
    // I think I'm misunderstanding the API. The matrix dimensions are:
    //   A: M × K where M=8 (RepeatCount=8 for XMX8), K=32
    //   B: K × N where K=32, N=8
    //   C: M × N where M=8, N=8
    // 
    // So this computes 8 output rows × 8 output columns × K=32
    // For GEMV with M=1, we'd waste 7/8 rows of A
    
    // For M=1, we might need a different builtin or manually zero A rows 1-7
}
)";

int main() {
    cl_int err;
    cl_platform_id platforms[16];
    cl_uint num_platforms;
    clGetPlatformIDs(16, platforms, &num_platforms);
    
    // Find Intel OpenCL Graphics platform
    cl_platform_id intel_gpu = NULL;
    cl_device_id gpu_device = NULL;
    for (cl_uint i = 0; i < num_platforms; i++) {
        char name[256];
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, 256, name, NULL);
        if (strstr(name, "OpenCL Graphics")) {
            clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, &gpu_device, NULL);
            intel_gpu = platforms[i];
            break;
        }
    }
    if (!gpu_device) {
        printf("Intel GPU not found\n");
        return 1;
    }
    
    char dname[256];
    clGetDeviceInfo(gpu_device, CL_DEVICE_NAME, 256, dname, NULL);
    printf("Device: %s\n", dname);
    
    cl_context ctx = clCreateContext(NULL, 1, &gpu_device, NULL, NULL, &err);
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, gpu_device, 0, &err);
    
    // Compile with the Intel subgroup extensions enabled
    const char *opts = "-cl-std=CL3.0";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &kernel_source, NULL, &err);
    err = clBuildProgram(prog, 1, &gpu_device, opts, NULL, NULL);
    
    if (err != CL_SUCCESS) {
        printf("Build failed (%d):\n", err);
        char log[16384];
        clGetProgramBuildInfo(prog, gpu_device, CL_PROGRAM_BUILD_LOG, 16384, log, NULL);
        printf("%s\n", log);
        clReleaseProgram(prog);
        clReleaseCommandQueue(queue);
        clReleaseContext(ctx);
        return 1;
    }
    
    printf("✓ Kernel compiled successfully!\n");
    
    // Create and run test1
    cl_kernel k1 = clCreateKernel(prog, "test1_simple_dpas", &err);
    if (err != CL_SUCCESS) {
        printf("✗ test1 kernel creation failed: %d\n", err);
    } else {
        printf("✓ test1_simple_dpas kernel created\n");
        
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 64, NULL, &err);
        clSetKernelArg(k1, 0, sizeof(cl_mem), &out_buf);
        
        size_t global = 16;
        size_t local = 16;
        err = clEnqueueNDRangeKernel(queue, k1, 1, NULL, &global, &local, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            printf("✗ test1 launch failed: %d\n", err);
        } else {
            clFinish(queue);
            int results[16];
            clEnqueueReadBuffer(queue, out_buf, CL_TRUE, 0, 64, results, 0, NULL, NULL);
            printf("  Results: %d %d\n", results[0], results[1]);
        }
        clReleaseMemObject(out_buf);
        clReleaseKernel(k1);
    }
    
    // Create and run test2
    cl_kernel k2 = clCreateKernel(prog, "test2_dpas_gemv", &err);
    if (err != CL_SUCCESS) {
        printf("✗ test2 kernel creation failed: %d\n", err);
    } else {
        printf("✓ test2_dpas_gemv kernel created\n");
        
        // Setup data
        int8_t act[32], wgt[32];
        int32_t wgt_vnni[8];
        for (int i = 0; i < 32; i++) act[i] = (int8_t)(i % 7 - 3);
        memset(wgt_vnni, 0, sizeof(wgt_vnni));
        for (int k = 0; k < 32; k++)
            for (int c = 0; c < 8; c++) {
                int8_t v = (int8_t)((k+c) % 15 - 7);
                ((int8_t*)&wgt_vnni[c])[(k/4)*4 + (k%4)] = v;  // wrong VNNI but just testing
            }
        
        cl_mem act_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 32, act, &err);
        cl_mem wgt_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 32, wgt_vnni, &err);
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 32, NULL, &err);
        
        clSetKernelArg(k2, 0, sizeof(cl_mem), &act_buf);
        clSetKernelArg(k2, 1, sizeof(cl_mem), &wgt_buf);
        clSetKernelArg(k2, 2, sizeof(cl_mem), &out_buf);
        
        size_t global = 16, local = 16;
        err = clEnqueueNDRangeKernel(queue, k2, 1, NULL, &global, &local, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            printf("✗ test2 launch failed: %d\n", err);
        } else {
            clFinish(queue);
            int results[8];
            clEnqueueReadBuffer(queue, out_buf, CL_TRUE, 0, 32, results, 0, NULL, NULL);
            printf("  Results:");
            for (int i = 0; i < 8; i++) printf(" %d", results[i]);
            printf("\n");
        }
        
        clReleaseMemObject(act_buf);
        clReleaseMemObject(wgt_buf);
        clReleaseMemObject(out_buf);
        clReleaseKernel(k2);
    }
    
    clReleaseProgram(prog);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
