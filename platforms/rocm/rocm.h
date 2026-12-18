#pragma once

#include <hip/hip_runtime_api.h>
#include <stdlib.h>

typedef struct {
    char gcnArchName[256];
    int warpSize;
    int multiProcessorCount;
    int l2CacheSize;
    int maxThreadsPerBlock;
    int maxThreadsPerMultiProcessor;
    int maxThreadsDim[3];
    int maxGridSize[3];
    size_t sharedMemPerBlock;
    size_t sharedMemPerBlockOptin;
    size_t maxSharedMemoryPerMultiProcessor;
    int cooperativeLaunch;
} ZmlHipDeviceProperties;

typedef hipError_t (*ZmlHipGetDeviceProperties)(hipDeviceProp_tR0600 *, int);
hipError_t zmlHipGetDeviceProperties(ZmlHipGetDeviceProperties getProperties, int ordinal, ZmlHipDeviceProperties *out);
