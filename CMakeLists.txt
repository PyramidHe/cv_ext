project(gvg_exploration)

cmake_minimum_required (VERSION 2.8) 
cmake_policy(SET CMP0015 NEW)

if(NOT DEFINED CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug")
endif(NOT DEFINED CMAKE_BUILD_TYPE) 


set(STD_FLAGS_DEBUG "-Wall -g -D__STDC_CONSTANT_MACROS -pthread")
set(STD_FLAGS_RELEASE "-Wall -D__STDC_CONSTANT_MACROS -pthread -export-dynamic -march=nocona -mfpmath=sse -ftree-vectorize -fextended-identifiers -O3")

FIND_PACKAGE( Boost REQUIRED )
INCLUDE_DIRECTORIES( ${Boost_INCLUDE_DIR} )

find_package(OpenMP REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS}")

find_package( OpenCV REQUIRED )
find_package(Eigen REQUIRED)

find_package(PCL 1.6 REQUIRED )
add_definitions(${PCL_DEFINITIONS})

add_subdirectory(${PROJECT_SOURCE_DIR}/libs/cv_ext)

include_directories(./include
                      ${CV_EXT_INCLUDE_DIR}
                      ${OpenCV_INCLUDE_DIRS}
                      ${EIGEN_INCLUDE_DIR}
                      ${PCL_INCLUDE_DIRS})

link_directories(${CV_EXT_LIB_DIR}
                 ${OpenCV_LIB_DIR} 
                 ${PCL_LIBRARY_DIRS})
                      
aux_source_directory( src GVG_EXPLORATION_SRC )

add_library(gvg_exploration STATIC ${GVG_EXPLORATION_SRC})
set_target_properties(gvg_exploration PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)

add_executable(test_gvg apps/test_gvg.cpp)
target_link_libraries( test_gvg
                       gvg_exploration
                       ${CV_EXT_LIBS}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES})
                       
set_target_properties( test_gvg PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)