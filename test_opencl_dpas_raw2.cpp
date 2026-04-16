#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>

int main() {
    cl_platform_id platforms[16];
    cl_uint num_platforms;
    clGetPlatformIDs(16, platforms, &num_platforms);
    
    for (cl_uint i = 0; i < num_platforms; i++) {
        char name[256], version[256];
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, 256, name, NULL);
        clGetPlatformInfo(platforms[i], CL_PLATFORM_VERSION, 256, version, NULL);
        printf("Platform %d: %s (%s)\n", i, name, version);
        
        cl_device_id devices[16];
        cl_uint num_devices;
        clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 16, devices, &num_devices);
        for (cl_uint j = 0; j < num_devices; j++) {
            char dname[256];
            cl_device_type dtype;
            clGetDeviceInfo(devices[j], CL_DEVICE_NAME, 256, dname, NULL);
            clGetDeviceInfo(devices[j], CL_DEVICE_TYPE, sizeof(dtype), &dtype, NULL);
            const char *type_str = dtype == CL_DEVICE_TYPE_GPU ? "GPU" : 
                                   dtype == CL_DEVICE_TYPE_CPU ? "CPU" : "OTHER";
            printf("  Device %d: %s (%s)\n", j, dname, type_str);
            
            if (dtype == CL_DEVICE_TYPE_GPU) {
                char ext[16384];
                clGetDeviceInfo(devices[j], CL_DEVICE_EXTENSIONS, 16384, ext, NULL);
                if (strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate"))
                    printf("    ✓ Has cl_intel_subgroup_matrix_multiply_accumulate\n");
                if (strstr(ext, "cl_intel_subgroup_split_matrix_multiply_accumulate"))
                    printf("    ✓ Has cl_intel_subgroup_split_matrix_multiply_accumulate\n");
                
                // Print all intel_subgroup extensions
                char ext2[16384];
                strcpy(ext2, ext);
                char *tok = strtok(ext2, " ");
                while (tok) {
                    if (strstr(tok, "intel_subgroup"))
                        printf("    EXT: %s\n", tok);
                    tok = strtok(NULL, " ");
                }
            }
        }
    }
    return 0;
}
