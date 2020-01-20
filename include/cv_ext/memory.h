#pragma once

#include <opencv2/opencv.hpp>

#if defined(__arm__) || defined(__aarch64__)

#include <cstdlib>
#define CV_EXT_CV_EXT_ALIGNED_MALLOC(size, alignment) aligned_alloc((size_t)(alignment), (size_t)(size))
#define CV_EXT_ALIGNED_FREE(p) free((void *)(p))

#else

#include <mm_malloc.h>
#define CV_EXT_ALIGNED_MALLOC(size, alignment) _mm_malloc((size_t)(size), (size_t)(alignment))
#define CV_EXT_ALIGNED_FREE(p) _mm_free((void *)(p))

#endif

#define CV_EXT_IS_ALIGNED(pointer, alignment) (((uintptr_t)(const void *)(pointer)) % (alignment) == 0)

namespace cv_ext
{
enum MemoryAlignment{ MEM_ALIGN_NONE = 1, MEM_ALIGN_16 = 16, MEM_ALIGN_32 = 32, MEM_ALIGN_64 = 64,
  MEM_ALIGN_128 = 128, MEM_ALIGN_256 = 256, MEM_ALIGN_512 = 512 };

inline bool isMemoryAligned( const cv::Mat &m, MemoryAlignment alignment )
{
  return ( CV_EXT_IS_ALIGNED(m.data, alignment) && CV_EXT_IS_ALIGNED(m.step[0], alignment) );
}

}

#if ( defined(CV_EXT_USE_SSE)  || defined(D2CO_USE_NEON) )
#define CV_EXT_DEFAULT_ALIGNMENT (cv_ext::MEM_ALIGN_16)
#elif defined(D2CO_USE_AVX)
#define CV_EXT_DEFAULT_ALIGNMENT (cv_ext::MEM_ALIGN_32)
#else
#define CV_EXT_DEFAULT_ALIGNMENT (cv_ext::MEM_ALIGN_NONE)
#endif
