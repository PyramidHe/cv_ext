#pragma once

/* Changes in MAJOR version make incompatible API changes
 * Changes in MINOR version add functionality in a backwards compatible manner
 * Changes in PATCH version make backwards compatible bug fixes */

#define CV_EXT_MAJOR_VERSION 2
#define CV_EXT_MINOR_VERSION 0
#define CV_EXT_PATCH_VERSION 0

#ifdef NDEBUG
  #ifndef CV_EXT_NO_DEBUG
    #define CV_EXT_NO_DEBUG
  #endif
#endif

#ifdef CV_EXT_NO_DEBUG
  #define cv_ext_assert(x)
#else
  #define cv_ext_assert(x) assert(x)
#endif