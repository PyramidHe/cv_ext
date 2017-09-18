project( cv_ext )

cmake_minimum_required (VERSION 2.8) 
cmake_policy(SET CMP0015 NEW)

if ("${CMAKE_BUILD_TYPE}" STREQUAL "")
  set(CMAKE_BUILD_TYPE "Release")
endif()

if(NOT DEFINED BUILD_CV_EXT_EXAMPLES)
  set(BUILD_CV_EXT_EXAMPLES "OFF")
endif()

# set(STD_FLAGS_DEBUG "-std=c++11 -Wall -g -D__STDC_CONSTANT_MACROS -D_GO_PARALLEL_ -pthread")
# set(STD_FLAGS_RELEASE "-std=c++11 -Wall -D__STDC_CONSTANT_MACROS -pthread -export-dynamic -march=native -mfpmath=sse -ftree-vectorize -fextended-identifiers -O3")

find_package(OpenMP 3.0 REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS} -std=c++11 -march=native")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS} -std=c++11 -march=native -O3")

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

endif( BUILD_CV_EXT_EXAMPLES )