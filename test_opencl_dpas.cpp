// Test OpenCL DPAS builtins on Intel Arc A770
// intel_sub_group_u8_i8_matrix_mad_k32 maps directly to DPAS hardware
// while preserving sub-group memory coalescing.
//
// Build: icpx -fsycl -O3 test_opencl_dpas.cpp -o test_opencl_dpas
// Or use OpenCL directly: clang -cl-std=CL3.0 -I$ONEAPI_ROOT/compiler/include test_opencl_dpas_cl.cl

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// We'll test via SYCL kernel using SPIR-V inline or the OpenCL interoperability
// First, let's test if we can call OpenCL kernels from SYCL

int main() {
    sycl::queue q(sycl::default_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    
    // Check if the device supports the Intel subgroup matrix multiply extension
    auto extensions = q.get_device().get_info<sycl::info::device::extensions>();
    bool has_matrix_mad = false;
    printf("Device extensions:\n");
    for (const auto& ext : extensions) {
        if (ext.find("matrix") != std::string::npos || 
            ext.find("intel_subgroup") != std::string::npos ||
            ext.find(" subgroup") != std::string::npos) {
            printf("  %s\n", ext.c_str());
        }
        if (ext.find("cl_intel_subgroup_matrix_multiply_accumulate") != std::string::npos) {
            has_matrix_mad = true;
        }
    }
    
    if (!has_matrix_mad) {
        printf("\ncl_intel_subgroup_matrix_multiply_accumulate NOT found in extensions\n");
        printf("Trying to use it anyway (may be implicitly supported)...\n");
    } else {
        printf("\ncl_intel_subgroup_matrix_multiply_accumulate SUPPORTED!\n");
    }
    
    // Test: Can we use the OpenCL builtin from within a SYCL kernel?
    // The SYCL kernel is compiled by the same frontend that supports these builtins
    // for Intel GPU targets.
    //
    // The builtin signature (from OpenCL extension spec):
    //   int8 intel_sub_group_u8_i8_matrix_mad_k32(uint8 a, int8 b, int8 acc)
    //   - a: uint8 (8 x uint32, each packing 4 int8 activation values) = 32 bytes
    //   - b: int8 (8 x int32, each packing 4 int8 weight values, VNNI) = 32 bytes  
    //   - acc: int8 (8 x int32 accumulator) = 32 bytes
    //   - returns: int8 (8 x int32 result) = 32 bytes
    //   - Computes: acc += a[32x8] * b[8x8] (8 rows x 8 cols x 32 K)
    //
    // This is EXACTLY what we need: one sub-group (16 threads) computes
    // 8 output elements (N=8) with K=32 per call.
    
    // For s4 (4-bit) weights, the builtin would be:
    //   int8 intel_sub_group_u8_u4_matrix_mad_k32(...)  -- maybe not available
    // But we can pack 4-bit as int8 after XOR 0x88, or use u8_i8 variant
    
    // Let's try using the builtin in a SYCL kernel via the Intel extension
    // In DPC++, OpenCL builtins can sometimes be called via __builtin_ or sycl::ext::
    
    constexpr int N = 8;
    int32_t hC[N] = {0};
    int32_t hExpected[N] = {0};
    
    // Setup test data
    int8_t hA[32];  // activation: 32 int8 values
    int8_t hB[32];  // weights: 8 cols x 32 K (but VNNI packed as 8 int32)
    
    for (int i = 0; i < 32; i++) hA[i] = (int8_t)(i % 7 - 3);
    
    // VNNI-packed B: 8 columns x 8 VNNI groups (K=32, packed 4 per int32)
    // B_vnni[col][kgroup] = pack of 4 int8 values
    int32_t hB_vnni[8]; // 8 int32, each packing 4 consecutive K values for one column
    int8_t hB_flat[32]; // flat B for reference: B[k][col], k=0..31, col=0..7
    memset(hB_flat, 0, 32);
    memset(hB_vnni, 0, sizeof(hB_vnni));
    
    for (int k = 0; k < 32; k++) {
        for (int c = 0; c < 8; c++) {
            int8_t val = (int8_t)((k + c) % 15 - 7);
            hB_flat[k * 8 + c] = val;
            // VNNI pack: element [k][c] → word[c], at byte position (k%4)
            int kgroup = k / 4;
            int kinner = k % 4;
            ((int8_t*)&hB_vnni[c])[kgroup * 4 + kinner] = val;
        }
    }
    
    // Expected: C[c] = sum_k A[k] * B[k][c]
    for (int c = 0; c < 8; c++) {
        hExpected[c] = 0;
        for (int k = 0; k < 32; k++)
            hExpected[c] += (int32_t)hA[k] * (int32_t)hB_flat[k * 8 + c];
    }
    
    // We need to figure out how a[] maps to sub-group threads.
    // In the OpenCL builtin, each thread provides:
    //   a: one uint (4 int8 values from activation, for its K-slice)
    //   b: one int32 (4 int8 weight values, VNNI-packed, for its column)
    // 
    // With sub-group size 16 and K=32: 32/4=8 elements per thread in K
    // Each thread handles 4 K values, 8 threads handle 32 K values
    // But sub-group is 16 threads... so maybe 2 K-slices per thread?
    //
    // Actually the spec says:
    //   uint8 a = each lane provides uint a[lane_id]
    //   int8 b = each lane provides int b[lane_id]  
    //   result = DPAS across all lanes
    //
    // For sub-group size 16 with u8_i8_matrix_mad_k32:
    //   - Each thread provides 1 uint for A (4 int8 values)
    //   - Each thread provides 1 int for B (4 int8 values, VNNI)
    //   - 16 threads × 4 values = 64 K values? No, K=32...
    //
    // Need to read the spec more carefully. Let's just test it.
    
    // Allocate device memory
    auto *dA = sycl::malloc_device<int8_t>(32, q);
    auto *dB = sycl::malloc_device<int32_t>(8, q);  // VNNI-packed B
    auto *dC = sycl::malloc_device<int32_t>(8, q);
    
    q.memcpy(dA, hA, 32);
    q.memcpy(dB, hB_vnni, 32);
    q.memset(dC, 0, 32);
    q.wait();
    
    // Test 1: Try calling via SYCL kernel with the OpenCL builtin
    // DPC++ supports OpenCL builtins on Intel GPU when you use the right headers
    printf("\nTest 1: Trying intel_sub_group_u8_i8_matrix_mad_k32 via SYCL kernel...\n");
    
    // The builtin may need to be accessed via sycl::ext::intel::experimental
    // or via a raw function declaration. Let's try several approaches.
    
    try {
        q.submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)), 
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                int lid = sg.get_local_id()[0];
                
                // Each thread loads its portion of A and B
                // For K=32 with 16 threads: each thread handles 2 K values
                // But the builtin packs 4 values per uint/int32
                
                // Load A: 32 int8 → 8 uint32 (each packing 4 int8)
                // Thread 0 handles uint32[0], thread 1 handles uint32[1], etc.
                // But we have 16 threads and only 8 uint32...
                
                // For the u8_i8_matrix_mad_k32 builtin with SIMD16:
                // Each thread provides 1 uint (4 int8 activation values)
                // 16 threads × 4 values = 64 K elements? But K=32...
                // 
                // Maybe with SIMD16, it's the "split" variant:
                // intel_sub_group_u8_i8_split_matrix_mad_k32
                // where each thread provides half the data
                
                // Let's just try the basic approach:
                // Pack A values for this thread
                uint32_t a_val = 0;
                if (lid < 8) {
                    a_val = *(uint32_t*)(dA + lid * 4);
                }
                
                uint32_t b_val = 0;
                if (lid < 8) {
                    b_val = *(uint32_t*)(((int8_t*)dB) + lid * 4);
                }
                
                // Try to call the builtin
                // On DPC++/Intel, these OpenCL builtins might be available
                // as plain function calls when targeting Intel GPU
                int32_t result = 0;
                
                // This is a guess at the API — may need adjustment
                // The actual builtin may be:
                // __intel_sub_group_u8_i8_matrix_mad_k32(a_val, b_val, 0)
                // or it may need the full sub-group collective call
                
                // For now, just store something to verify the kernel runs
                if (lid < 8) {
                    dC[lid] = a_val + b_val;  // placeholder
                }
            });
        }).wait();
        printf("  Kernel ran (placeholder result)\n");
    } catch (sycl::exception &e) {
        printf("  FAIL: %s\n", e.what());
    }
    
    // Test 2: Use raw OpenCL via interop
    printf("\nTest 2: Trying raw OpenCL with intel_sub_group builtins...\n");
    
    // Get the OpenCL context and device from SYCL
    auto ctx = q.get_context();
    auto dev = q.get_device();
    
    // Check if we can get the underlying CL objects
    // SYCL 2020 has get_native<backend::opencl>() for interop
    
    // Actually, let's write a standalone OpenCL program to test
    printf("  (Will test via standalone OpenCL program)\n");
    
    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
    
    printf("\nDone\n");
    return 0;
}
