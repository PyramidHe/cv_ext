project( cv_ext )

cmake_minimum_required(VERSION 3.0)

add_subdirectory(doc)

set(VERSION_MAJOR   0   CACHE STRING "Project major version number.")
set(VERSION_MINOR   1   CACHE STRING "Project minor version number.")
set(VERSION_PATCH   0   CACHE STRING "Project patch version number.")
mark_as_advanced(VERSION_MAJOR VERSION_MINOR VERSION_PATCH)

if(NOT CMAKE_BUILD_TYPE)
    message(STATUS "Build type automatically set to 'Release'")
    set(CMAKE_BUILD_TYPE "Release" )
else(NOT CMAKE_BUILD_TYPE)
    message(STATUS "Build type: '${CMAKE_BUILD_TYPE}'") 
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(STATUS "WARNING: you will get poor performance!")
    endif(CMAKE_BUILD_TYPE STREQUAL "Debug")
endif(NOT CMAKE_BUILD_TYPE)

option(BUILD_CV_EXT_EXAMPLES "Build examples" OFF)

option(USE_SSE "Build with SSE3+ support" ON)
option(USE_AVX "Build with AVX/AVX2 support" OFF)
option(USE_NEON "Build with NEON support" OFF)

find_package(OpenMP REQUIRED)

# This is to be complinat with OpenCV >= 3.3.1
set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -DOPENCV_TRAITS_ENABLE_DEPRECATED")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
  message(STATUS "Compiling for x86 / x86_64 architectures")
  
  if(USE_SSE)
      add_definitions(-DCV_EXT_USE_SSE )
      set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -msse3")
  endif(USE_SSE)
    
  if(USE_AVX)
      add_definitions(-DCV_EXT_USE_AVX )
      set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -mavx2 -mfma -march=core-avx2")
  endif(USE_AVX)
  
  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=nocona")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} ${EXTRA_CXX_FLAGS}")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} ${EXTRA_CXX_FLAGS} -O3")
  
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(armv7)")
  message(STATUS "Compiling for ARM v7 architectures")
  
  if(USE_NEON)
      add_definitions(-DCV_EXT_USE_NEON )
  endif(USE_NEON)

  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=nocona")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} -std=c++11")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} -std=c++11 -mcpu=cortex-a53 -mfloat-abi=hard -mfpu=neon-fp-armv8 -mneon-for-64bits -O3")

elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64)")
  message(STATUS "Compiling for aarch64 architectures")
  
  if(USE_NEON)
      add_definitions(-DCV_EXT_USE_NEON )
  endif(USE_NEON)

  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=nocona")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} -std=c++11")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} -std=c++11 -O3 -ffast-math -flto -march=armv8-a+crypto -mcpu=cortex-a57+crypto -O3")
  
else()
  message(STATUS "Unsupported architecture: using default compiler flags")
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


include_directories(./include
                      ${PCL_INCLUDE_DIRS}
                      ${CERES_INCLUDE_DIRS}
                      ${OpenCV_INCLUDE_DIRS}
                      ${Boost_INCLUDE_DIRS}
                      ${EIGEN3_INCLUDE_DIR})

link_directories(${OpenCV_LIB_DIR})

aux_source_directory( src CV_EXT_SRC )

add_library(cv_ext SHARED ${CV_EXT_SRC})
target_link_libraries( cv_ext PUBLIC
                       ${Boost_LIBRARIES}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES}
                       ${CERES_LIBRARIES}
                       ${LIBUUID_LIBRARIES})

set_target_properties(cv_ext PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/lib)
set_target_properties(cv_ext PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/lib)

if( BUILD_CV_EXT_EXAMPLES )

message("Building examples")

add_executable(test_conversions examples/test_conversions.cpp)
target_link_libraries( test_conversions
                       cv_ext)
                       
set_target_properties( test_conversions PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_aligned_mat examples/test_aligned_mat.cpp)
target_link_libraries( test_aligned_mat
                       cv_ext)
                       
set_target_properties( test_aligned_mat PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_skeleton examples/test_skeleton.cpp)
target_link_libraries( test_skeleton
                       cv_ext)
                       
set_target_properties( test_skeleton PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_projector examples/test_projector.cpp)
target_link_libraries( test_projector
                       cv_ext)
                       
set_target_properties( test_projector PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_image_statistics examples/test_image_statistics.cpp)
target_link_libraries( test_image_statistics
                       cv_ext)
                       
set_target_properties( test_image_statistics PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_hdr examples/test_hdr.cpp)
target_link_libraries( test_hdr
                       cv_ext)
                       
set_target_properties( test_hdr PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_shapes examples/test_shapes.cpp)
target_link_libraries( test_shapes
                       cv_ext)
                       
set_target_properties( test_shapes PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_image_inspection examples/test_image_inspection.cpp)
target_link_libraries( test_image_inspection
                       cv_ext)
set_target_properties( test_image_inspection PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(cam_calib examples/cam_calib.cpp examples/apps_utils.cpp )
target_link_libraries( cam_calib
                       cv_ext)
set_target_properties( cam_calib PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin )

add_executable(stereo_cam_calib examples/stereo_cam_calib.cpp examples/apps_utils.cpp )
target_link_libraries( stereo_cam_calib
                       cv_ext)
set_target_properties( stereo_cam_calib PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin )

add_executable(test_find_extrinsics examples/test_find_extrinsics.cpp examples/apps_utils.cpp )
target_link_libraries( test_find_extrinsics
                       cv_ext)
set_target_properties( test_find_extrinsics PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin )

add_executable(test_stereo_rectification examples/sample_rectify.cpp)
target_link_libraries( test_stereo_rectification
                       cv_ext)
set_target_properties( test_stereo_rectification PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin )

endif( BUILD_CV_EXT_EXAMPLES )
