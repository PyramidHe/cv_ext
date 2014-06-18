project( object_recogntion )

cmake_minimum_required (VERSION 2.8) 
cmake_policy(SET CMP0015 NEW)

set(BUILD_EXAMPLES "ON")

if(NOT DEFINED CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif(NOT DEFINED CMAKE_BUILD_TYPE) 

set(STD_FLAGS_DEBUG "-Wall -g -D__STDC_CONSTANT_MACROS -pthread")
set(STD_FLAGS_RELEASE "-Wall -D__STDC_CONSTANT_MACROS -pthread -export-dynamic -march=nocona -mfpmath=sse -ftree-vectorize -fextended-identifiers -O3")

find_package(OpenMP REQUIRED)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS}")

find_package( OpenCV 3.0 REQUIRED )
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}/cmake/Modules/")
find_package(Eigen REQUIRED)

find_package(PCL 1.6 REQUIRED )
add_definitions(${PCL_DEFINITIONS})

find_package(Ceres REQUIRED)
    
add_subdirectory(${PROJECT_SOURCE_DIR}/externals/cv_ext)

if(NOT DEFINED EIGEN_INCLUDE_DIR)
  set(EIGEN_INCLUDE_DIR /usr/include/eigen3)
endif(NOT DEFINED EIGEN_INCLUDE_DIR) 

find_library(DIME_LIBS dime )

include_directories(./include
                      /usr/include
                      ${CV_EXT_INCLUDE_DIR}
                      ${OpenCV_INCLUDE_DIRS}
                      ${EIGEN_INCLUDE_DIR}
                      ${PCL_INCLUDE_DIRS}
                      ${CERES_INCLUDE_DIRS})

link_directories(${CV_EXT_LIB_DIR}
                 ${OpenCV_LIB_DIR} 
                 ${PCL_LIBRARY_DIRS})

aux_source_directory( src OBJECT_RECOGNTION_SRC )

add_library(object_recogntion STATIC ${OBJECT_RECOGNTION_SRC})
set_target_properties(object_recogntion PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)

add_executable(test_recognition apps/test_recognition.cpp)
target_link_libraries( test_recognition
                       object_recogntion
                       ${CV_EXT_LIBS}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES})
set_target_properties( test_recognition PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)
                       
add_executable(test_binary apps/test_binary.cpp)
target_link_libraries( test_binary
                       object_recogntion
                       ${CV_EXT_LIBS}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES})
set_target_properties( test_binary PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

add_executable(test_dxf apps/test_dxf.cpp)
target_link_libraries( test_dxf
                       object_recogntion
                       ${DIME_LIBS}
                       ${CV_EXT_LIBS}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES})
set_target_properties( test_dxf PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

add_executable(test_chamfer apps/test_chamfer.cpp)
target_link_libraries( test_chamfer
                       object_recogntion
                       ${DIME_LIBS}
                       ${CV_EXT_LIBS}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES}
                       ${CERES_LIBRARIES})
set_target_properties( test_chamfer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)

add_executable(test_chamfer_stack apps/test_chamfer_stack.cpp)
target_link_libraries( test_chamfer_stack
                       object_recogntion
                       ${DIME_LIBS}
                       ${CV_EXT_LIBS}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES}
                       ${CERES_LIBRARIES})
set_target_properties( test_chamfer_stack PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)
