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

find_package(OpenMP REQUIRED)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
  message(STATUS "Compiling for x86 / x86_64 architectures")
  
  set(EXTRA_CXX_FLAGS "${EXTRA_CXX_FLAGS} -Wall -Wpedantic -Wno-narrowing -Wno-deprecated -std=c++11 -march=native")
  
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} ${EXTRA_CXX_FLAGS}")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} ${EXTRA_CXX_FLAGS} -O3")
  
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(armv7)")
  message(STATUS "Compiling for ARM v7 architectures")
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} -std=c++11")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} -std=c++11 -mcpu=cortex-a53 -mfloat-abi=hard -mfpu=neon-fp-armv8 -mneon-for-64bits -O3")  
else()
  message(STATUS "Unsupported architecture: using default compiler flags")
endif ()


find_package( OpenCV REQUIRED )
find_package( Eigen3 REQUIRED )

find_package(PCL 1.6 REQUIRED )
add_definitions(${PCL_DEFINITIONS})

FIND_PACKAGE(Ceres REQUIRED)
INCLUDE_DIRECTORIES( ${PCL_INCLUDE_DIRS}
                     ${CERES_INCLUDE_DIRS})

set (CV_EXT_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include PARENT_SCOPE)
set (CV_EXT_LIB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/lib PARENT_SCOPE)
set (CV_EXT_LIBS cv_ext PARENT_SCOPE)

include_directories(./include
                      ${OpenCV_INCLUDE_DIRS}
                      ${EIGEN3_INCLUDE_DIR})

link_directories(${OpenCV_LIB_DIR})

aux_source_directory( src CV_EXT_SRC )

add_library(cv_ext STATIC ${CV_EXT_SRC})
target_link_libraries( cv_ext 
                       ${PCL_LIBRARIES})
set_target_properties(cv_ext PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/lib)

if( BUILD_CV_EXT_EXAMPLES )

message("Building examples")

add_executable(test_conversions examples/test_conversions.cpp)
target_link_libraries( test_conversions
                       cv_ext
                       ${OpenCV_LIBS})
                       
set_target_properties( test_conversions PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_aligned_mat examples/test_aligned_mat.cpp)
target_link_libraries( test_aligned_mat
                       cv_ext
                       ${OpenCV_LIBS})
                       
set_target_properties( test_aligned_mat PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_skeleton examples/test_skeleton.cpp)
target_link_libraries( test_skeleton
                       cv_ext
                       ${OpenCV_LIBS})
                       
set_target_properties( test_skeleton PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_projector examples/test_projector.cpp)
target_link_libraries( test_projector
                       cv_ext
                       ${OpenCV_LIBS}
                       ${CERES_LIBRARIES})
                       
set_target_properties( test_projector PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_image_statistics examples/test_image_statistics.cpp)
target_link_libraries( test_image_statistics
                       cv_ext
                       ${OpenCV_LIBS}
                       ${CERES_LIBRARIES})
                       
set_target_properties( test_image_statistics PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_hdr examples/test_hdr.cpp)
target_link_libraries( test_hdr
                       cv_ext
                       ${OpenCV_LIBS}
                       ${CERES_LIBRARIES})
                       
set_target_properties( test_hdr PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_shapes examples/test_shapes.cpp)
target_link_libraries( test_shapes
                       cv_ext
                       ${OpenCV_LIBS}
                       ${CERES_LIBRARIES})
                       
set_target_properties( test_shapes PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_image_inspection examples/test_image_inspection.cpp)
target_link_libraries( test_image_inspection
                       cv_ext
                       ${OpenCV_LIBS}
                       ${CERES_LIBRARIES})
set_target_properties( test_image_inspection PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

add_executable(test_camera_calib examples/test_camera_calib.cpp examples/app_utils.cpp )
target_link_libraries( test_camera_calib
                       cv_ext
                       ${OpenCV_LIBS}
                       ${Boost_LIBRARIES})
set_target_properties( test_camera_calib PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin )

add_executable(test_find_extrinsics examples/test_find_extrinsics.cpp examples/app_utils.cpp )
target_link_libraries( test_find_extrinsics
                       ${OpenCV_LIBS}
                       ${Boost_LIBRARIES})
set_target_properties( test_find_extrinsics PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin )

endif( BUILD_CV_EXT_EXAMPLES )
