#pragma once

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef GLACIER_WAVE_SIZE
  #ifdef __AMDGCN_WAVEFRONT_SIZE
    #define GLACIER_WAVE_SIZE __AMDGCN_WAVEFRONT_SIZE
  #else
    #define GLACIER_WAVE_SIZE warpSize
  #endif
#endif
#else
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef GLACIER_WAVE_SIZE
#define GLACIER_WAVE_SIZE 32
#endif
#endif
