project(test_voronoi_skeleton)

cmake_minimum_required (VERSION 2.8) 
cmake_policy(SET CMP0015 NEW)

set(CMAKE_BUILD_TYPE "Debug")

set(STD_FLAGS_DEBUG "-Wall -g -D__STDC_CONSTANT_MACROS -pthread")
set(STD_FLAGS_RELEASE "-Wall -D__STDC_CONSTANT_MACROS -pthread -export-dynamic -march=nocona -mfpmath=sse -ftree-vectorize -fextended-identifiers -O3")

FIND_PACKAGE( Boost REQUIRED )
INCLUDE_DIRECTORIES( ${Boost_INCLUDE_DIR} )

find_package(OpenMP REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS}")

find_package( OpenCV REQUIRED )
include_directories(. ${OpenCV_INCLUDE_DIRS})
link_directories(${OpenCV_LIB_DIR})

set(test_voronoi_skeleton_SRCS test_voronoi_skeleton.cpp cv_img_skeleton.cpp)
set(test_gvg_SRCS quadratic_fitting.cpp scan_2d_proc.cpp sim_range_finder_2d.cpp test_gvg.cpp cv_img_inspection_primitives.cpp lmmin.c basic_optimizer.cpp)

add_executable(test_voronoi_skeleton ${test_voronoi_skeleton_SRCS})
target_link_libraries(test_voronoi_skeleton ${OpenCV_LIBS})
install(TARGETS test_voronoi_skeleton RUNTIME DESTINATION bin)

add_executable(test_gvg ${test_gvg_SRCS})
target_link_libraries(test_gvg ${OpenCV_LIBS} ${Boost_LIBRARIES})
install(TARGETS test_gvg RUNTIME DESTINATION bin)