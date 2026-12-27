// The few HIP names the server's headers use, for the CPU test server (tests/testbed). One pretend card with 64 GB free, so
// the real argument and context-fit code runs. No GPU library is linked. Anything that would touch a card returns an error.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef __host__
#define __host__
#define __device__
#endif
enum hipError_t { hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorOutOfMemory = 2, hipErrorNoDevice = 100, hipErrorNotSupported = 801 };
typedef struct ihipStream_t * hipStream_t;
typedef struct ihipEvent_t * hipEvent_t;
typedef struct ihipGraph * hipGraph_t;
typedef struct hipGraphExec * hipGraphExec_t;
enum hipMemcpyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice, hipMemcpyDefault };
struct hipDeviceProp_t { char name[256]; size_t totalGlobalMem; int gcnArch; char gcnArchName[256]; };
inline const char * hipGetErrorString(hipError_t e) { return e == hipSuccess ? "no error" : "no GPU: the CPU test server"; }
inline hipError_t hipGetDeviceCount(int * n) { *n = 1; return hipSuccess; }
inline hipError_t hipGetDevice(int * d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int d) { return d == 0 ? hipSuccess : hipErrorNoDevice; }
inline hipError_t hipMemGetInfo(size_t * fr, size_t * tot) { *fr = (size_t) 63 << 30; *tot = (size_t) 64 << 30; return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t * p, int) { memset(p, 0, sizeof *p); snprintf(p->name, sizeof p->name, "CPU test server"); return hipSuccess; }
inline hipError_t hipDeviceGetPCIBusId(char *, int, int) { return hipErrorNotSupported; }
inline hipError_t hipMalloc(void ** p, size_t) { *p = nullptr; return hipErrorNotSupported; }
inline hipError_t hipFree(void *) { return hipSuccess; }
inline hipError_t hipHostMalloc(void ** p, size_t, unsigned = 0) { *p = nullptr; return hipErrorNotSupported; }
inline hipError_t hipHostFree(void *) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void *, const void *, size_t, hipMemcpyKind, hipStream_t = nullptr) { return hipErrorNotSupported; }
inline hipError_t hipMemcpy(void *, const void *, size_t, hipMemcpyKind) { return hipErrorNotSupported; }
inline hipError_t hipMemcpyWithStream(void *, const void *, size_t, hipMemcpyKind, hipStream_t) { return hipErrorNotSupported; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipErrorNotSupported; }
#define hipEventDisableTiming 2
inline hipError_t hipEventCreateWithFlags(hipEvent_t *, unsigned) { return hipErrorNotSupported; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t = nullptr) { return hipErrorNotSupported; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipErrorNotSupported; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipErrorNotSupported; }
