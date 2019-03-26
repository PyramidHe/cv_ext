project( cv_ext )

message("Project ${PROJECT_NAME}")

cmake_minimum_required(VERSION 3.0)

add_subdirectory(doc)

set(VERSION_MAJOR   0   CACHE STRING "Project major version number.")
set(VERSION_MINOR   1   CACHE STRING "Project minor version number.")
set(VERSION_PATCH   0   CACHE STRING "Project patch version number.")
mark_as_advanced(VERSION_MAJOR VERSION_MINOR VERSION_PATCH)

if(NOT CMAKE_BUILD_TYPE)
    message("Build type automatically set to 'Release'")
    set(CMAKE_BUILD_TYPE "Release" )
else(NOT CMAKE_BUILD_TYPE)
    message("Build type: '${CMAKE_BUILD_TYPE}'") 
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(WARNING "WARNING: you will get poor performance!")
    endif(CMAKE_BUILD_TYPE STREQUAL "Debug")
endif(NOT CMAKE_BUILD_TYPE)

option(BUILD_EXAMPLES "Build examples" OFF)

option(USE_SSE "Build with SSE3+ support" ON)
option(USE_AVX "Build with AVX/AVX2 support" OFF)
option(USE_NEON "Build with NEON support" OFF)

find_package(OpenMP REQUIRED)

# This is to be complinat with OpenCV >= 3.3.1
set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -DOPENCV_TRAITS_ENABLE_DEPRECATED")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
  message("Compiling for x86 / x86_64 architectures")
    
  if(USE_AVX)
      add_definitions(-DCV_EXT_USE_AVX )
      set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -mavx2 -mfma -march=core-avx2")
  elseif(USE_SSE)
      add_definitions(-DCV_EXT_USE_SSE )
      set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -msse3")
  endif()
  
  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=nocona")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} ${EXTRA_CXX_FLAGS}")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} ${EXTRA_CXX_FLAGS} -O3")
  
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(armv7)")
  message("Compiling for ARM v7 architectures")
  
  if(USE_NEON)
      add_definitions(-DCV_EXT_USE_NEON )
  endif(USE_NEON)

  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=nocona")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} -std=c++11")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} -std=c++11 -mcpu=cortex-a53 -mfloat-abi=hard -mfpu=neon-fp-armv8 -mneon-for-64bits -O3")

elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64)")
  message("Compiling for aarch64 architectures")
  
  if(USE_NEON)
      add_definitions(-DCV_EXT_USE_NEON )
  endif(USE_NEON)

  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=nocona")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} -std=c++11")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} -std=c++11 -O3 -ffast-math -flto -march=armv8-a+crypto -mcpu=cortex-a57+crypto -O3")
  
else()
  message(WARNING "Unsupported architecture: using default compiler flags")
endif ()

find_package( OpenCV REQUIRED )
find_package( Eigen3 REQUIRED )

if(NOT DEFINED EIGEN3_INCLUDE_DIR)
  find_path(EIGEN3_INCLUDE_DIR eigen3)
endif(NOT DEFINED EIGEN3_INCLUDE_DIR)

find_package(PCL 1.6 REQUIRED )
add_definitions(${PCL_DEFINITIONS})
list(REMOVE_ITEM PCL_LIBRARIES "vtkproj4")

find_package( Boost COMPONENTS program_options filesystem system REQUIRED )

find_package(Ceres REQUIRED)

find_library( LIBUUID_LIBRARIES uuid)

link_directories(${OpenCV_LIB_DIR})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)


add_subdirectory(src)

if( BUILD_EXAMPLES )
add_subdirectory(examples)
endif( BUILD_EXAMPLES )
