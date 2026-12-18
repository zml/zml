#include "rocm.h"

#include <string.h>

_Static_assert(
    sizeof(((ZmlHipDeviceProperties *)0)->gcnArchName) == sizeof(((hipDeviceProp_tR0600 *)0)->gcnArchName),
    "ZmlHipDeviceProperties.gcnArchName must match hipDeviceProp_tR0600.gcnArchName"
);

// Zig's translate-c makes hipDeviceProp_tR0600 opaque because its nested
// hipDeviceArch_t contains bitfields. Copy the fields in C so Zig can use
// the same hipGetDevicePropertiesR0600 query as XLA without duplicating
// HIP's struct layout.
hipError_t zmlHipGetDeviceProperties(ZmlHipGetDeviceProperties getProperties, int ordinal, ZmlHipDeviceProperties *out) {
    hipDeviceProp_tR0600 p = {0};
    hipError_t status = getProperties(&p, ordinal);
    if (status != hipSuccess) return status;

    *out = (ZmlHipDeviceProperties){
        .gcnArchName = {0},
        .warpSize = p.warpSize,
        .multiProcessorCount = p.multiProcessorCount,
        .l2CacheSize = p.l2CacheSize,
        .maxThreadsPerBlock = p.maxThreadsPerBlock,
        .maxThreadsPerMultiProcessor = p.maxThreadsPerMultiProcessor,
        .maxThreadsDim = {p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]},
        .maxGridSize = {p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]},
        .sharedMemPerBlock = p.sharedMemPerBlock,
        .sharedMemPerBlockOptin = p.sharedMemPerBlockOptin,
        .maxSharedMemoryPerMultiProcessor = p.maxSharedMemoryPerMultiProcessor,
        .cooperativeLaunch = p.cooperativeLaunch,
    };
    memcpy(out->gcnArchName, p.gcnArchName, sizeof(out->gcnArchName) - 1);
    out->gcnArchName[sizeof(out->gcnArchName) - 1] = '\0';
    return hipSuccess;
}
