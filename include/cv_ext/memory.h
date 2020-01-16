#pragma once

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
