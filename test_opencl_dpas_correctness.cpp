// OpenCL DPAS correctness test — verify intel_sub_group_u8_i8_split_matrix_mad_k32
// produces mathematically correct results on Intel Arc A770

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *kernel_source = R"(
// intel_sub_group_u8_i8_split_matrix_mad_k32
// Computes: C[MxN] += A[MxK] * B[KxN] where M=?, N=2, K=32
// 
// For the "split" variant with SIMD16:
// Each pair of lanes (2i, 2i+1) produces one column of output
// So with 16 lanes → 8 output columns... but return type is int2
// which gives 2 int32 per lane.
// 
// Actually the return type int2 means 2 accumulators per lane.
// With 16 lanes: 16 × 2 = 32 int32 outputs? No, that can't be right.
//
// Let me study the spec more carefully:
// From cl_intel_subgroup_split_matrix_multiply_accumulate:
// 
// "This extension adds split matrix multiplicationaccumulate 
//  instructions for Intel processors. This is similar to
//  cl_intel_subgroup_matrix_multiply_accumulate but produces
//  two rows of result values per work-item."
//
// int2 intel_sub_group_u8_i8_split_matrix_mad_k32(uint a, int8 b, int2 acc)
// 
// - a: uint per work-item (4 x uint8 packed as activation row)
// - b: int8 per work-item (8 x int32 VNNI-packed weights)
// - The subgroup collectively processes the matrix multiply
// - Returns int2 (2 accumulator values per work-item)
//
// For SIMD16 (sub_group_size=16):
//   16 work-items each provide 1 uint of A → 16 × 4 = 64 activation values
//   But K=32... so maybe the "split" means each pair of lanes handles half of K?
//   Lane (2i, 2i+1): lane 2i handles K[0:15], lane 2i+1 handles K[16:31]
//   Result: 2 outputs per lane pair × 8 pairs = 16 output values
//
// OR: The "2 rows" means each work-item gets 2 output values,
// and the 16 work-items give 16 × 2 = 32 output values total.
// But for a 8×8 matrix with K=32: 64 outputs, not 32.
//
// Let me just test systematically.

__kernel void test_correctness(
    __global const uchar* activation,  // 32 int8 values (K=32)
    __global const int*   weights_vnni, // VNNI-packed B[32K x 8N] 
    __global int*         output,       // output buffer
    __global int*         debug_a,      // debug: what each thread sees for A
    __global int*         debug_b       // debug: what each thread sees for B
) {
    uint lid = get_sub_group_local_id();
    uint sgid = get_sub_group_id();
    
    // Each thread loads 2 bytes of activation (32 bytes / 16 threads = 2 each)
    // Pack into uint for the builtin
    uint a_val = 0;
    // Load 2 bytes, zero-extend to uint (4 bytes)
    // This gives us 2 int8 values per thread, 16 threads × 2 = 32 total
    a_val = (uint)(*(activation + lid * 2)) | ((uint)(*(activation + lid * 2 + 1)) << 8);
    // Actually the builtin expects 4 int8 values packed in uint
    // But we only have 2 per thread. Let's pad.
    // a_val = int8(2 bytes) | 0x0000 for the other 2 bytes
    
    // For B: each thread needs 8 int32 (int8 type = 8 x int32)
    // But we only have 8 columns with 32 K values each
    // VNNI packed: 32/4 = 8 int32 per column, 8 columns = 64 int32 total
    // Each thread provides 8 int32... 16 threads × 8 = 128 int32
    // But we only have 64. Hmm.
    //
    // For the split variant, maybe the B data is split across lane pairs?
    // Lane 2i and 2i+1 share the B data for output column pair i/2?
    
    // Let me try: each thread loads 4 int32 from weights
    // (half of the 8 int32 needed for full B)
    int8 b_val = (int8)(0);
    // Load weights for this lane
    // With 16 lanes, and 64 int32 total:
    // Each lane loads 4 int32
    if (lid < 16) {
        b_val.s0 = weights_vnni[lid * 4 + 0];
        b_val.s1 = weights_vnni[lid * 4 + 1];
        b_val.s2 = weights_vnni[lid * 4 + 2];
        b_val.s3 = weights_vnni[lid * 4 + 3];
    }
    
    // Debug: store what we're passing
    debug_a[lid] = (int)a_val;
    for (int i = 0; i < 8; i++)
        debug_b[lid * 8 + i] = b_val[i];
    
    // Call DPAS
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}

// Simpler test: all threads pass the same simple values
__kernel void test_identity(
    __global int* output
) {
    uint lid = get_sub_group_local_id();
    
    // Each thread passes a = {lid, lid, lid, lid} as 4 uint8
    uint a_val = (uint)lid | ((uint)lid << 8) | ((uint)lid << 16) | ((uint)lid << 24);
    
    // B = identity-like: only column 0 has values
    int8 b_val = (int8)(0);
    if (lid == 0) {
        b_val.s0 = 0x01010101;  // column 0: all 1s (4 int8 values)
    }
    
    int2 acc = (int2)(0);
    int2 result = intel_sub_group_u8_i8_split_matrix_mad_k32(a_val, b_val, acc);
    
    output[lid * 2 + 0] = result.s0;
    output[lid * 2 + 1] = result.s1;
}
)";

cl_platform_id find_intel_gpu(cl_device_id *dev) {
    cl_platform_id platforms[16]; cl_uint np;
    clGetPlatformIDs(16, platforms, &np);
    for (cl_uint i = 0; i < np; i++) {
        char name[256];
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, 256, name, NULL);
        if (strstr(name, "OpenCL Graphics")) {
            clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, dev, NULL);
            return platforms[i];
        }
    }
    return NULL;
}

int main() {
    cl_device_id dev;
    cl_platform_id plat = find_intel_gpu(&dev);
    if (!dev) { printf("No Intel GPU\n"); return 1; }
    
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, dname, NULL);
    printf("Device: %s\n", dname);
    
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, 0, &err);
    
    cl_program prog = clCreateProgramWithSource(ctx, 1, &kernel_source, NULL, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[16384];
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 16384, log, NULL);
        printf("Build failed:\n%s\n", log);
        return 1;
    }
    printf("✓ Compiled\n");
    
    // Test identity
    {
        cl_kernel k = clCreateKernel(prog, "test_identity", &err);
        cl_mem out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 128, NULL, &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &out);
        size_t g=16, l=16;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        int res[32];
        clEnqueueReadBuffer(q, out, CL_TRUE, 0, 128, res, 0, NULL, NULL);
        printf("\ntest_identity results (per lane):\n");
        for (int i = 0; i < 16; i++)
            printf("  lane %2d: [%d, %d]\n", i, res[i*2], res[i*2+1]);
        clReleaseMemObject(out);
        clReleaseKernel(k);
    }
    
    // Test with known activation and weights
    {
        // Create simple test data
        int8_t act[32];
        int32_t wgt[64]; // 8 cols × 8 VNNI int32 per col
        memset(act, 0, 32);
        memset(wgt, 0, 256);
        
        // Activation: all 1s
        for (int i = 0; i < 32; i++) act[i] = 1;
        
        // Weights: column 0 = all 1s (VNNI packed), rest = 0
        // VNNI: wgt[col*8 + kgroup] = pack of 4 int8 values
        for (int kgroup = 0; kgroup < 8; kgroup++) {
            ((int8_t*)&wgt[0 * 8 + kgroup])[0] = 1;
            ((int8_t*)&wgt[0 * 8 + kgroup])[1] = 1;
            ((int8_t*)&wgt[0 * 8 + kgroup])[2] = 1;
            ((int8_t*)&wgt[0 * 8 + kgroup])[3] = 1;
        }
        // Expected: C[0] = sum of 32 × 1×1 = 32
        
        cl_mem act_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 32, act, &err);
        cl_mem wgt_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 256, wgt, &err);
        cl_mem out_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 128, NULL, &err);
        cl_mem dbg_a = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 64, NULL, &err);
        cl_mem dbg_b = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 512, NULL, &err);
        
        cl_kernel k = clCreateKernel(prog, "test_correctness", &err);
        clSetKernelArg(k, 0, sizeof(cl_mem), &act_buf);
        clSetKernelArg(k, 1, sizeof(cl_mem), &wgt_buf);
        clSetKernelArg(k, 2, sizeof(cl_mem), &out_buf);
        clSetKernelArg(k, 3, sizeof(cl_mem), &dbg_a);
        clSetKernelArg(k, 4, sizeof(cl_mem), &dbg_b);
        
        size_t g=16, l=16;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
        clFinish(q);
        
        int res[32], da[16], db[128];
        clEnqueueReadBuffer(q, out_buf, CL_TRUE, 0, 128, res, 0, NULL, NULL);
        clEnqueueReadBuffer(q, dbg_a, CL_TRUE, 0, 64, da, 0, NULL, NULL);
        clEnqueueReadBuffer(q, dbg_b, CL_TRUE, 0, 512, db, 0, NULL, NULL);
        
        printf("\ntest_correctness (all-1s activation, column-0 all-1s weights):\n");
        printf("Expected: C[0] = 32 (1×1 summed 32 times)\n");
        printf("Debug A values per lane:\n");
        for (int i = 0; i < 16; i++) printf("  lane %2d: a=0x%08X\n", i, da[i]);
        
        printf("Results per lane:\n");
        for (int i = 0; i < 16; i++)
            printf("  lane %2d: [%d, %d]\n", i, res[i*2], res[i*2+1]);
        
        clReleaseMemObject(act_buf);
        clReleaseMemObject(wgt_buf);
        clReleaseMemObject(out_buf);
        clReleaseMemObject(dbg_a);
        clReleaseMemObject(dbg_b);
        clReleaseKernel(k);
    }
    
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    printf("\nDone\n");
    return 0;
}
