project( rgbd_tracker )

cmake_minimum_required (VERSION 2.8) 
cmake_policy(SET CMP0015 NEW)

set(CMAKE_BUILD_TYPE "Release")

set(STD_FLAGS_DEBUG "-Wall -g -D__STDC_CONSTANT_MACROS -pthread")
set(STD_FLAGS_RELEASE "-Wall -D__STDC_CONSTANT_MACROS -pthread -export-dynamic -march=nocona -mfpmath=sse -ftree-vectorize -fextended-identifiers -O3")

# find_package(OpenMP REQUIRED)
# set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} ${OpenMP_CXX_FLAGS}")
# set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${OpenMP_CXX_FLAGS}")

find_package( OpenCV REQUIRED )

find_package(Eigen REQUIRED)

find_package(Qt4 REQUIRED)
set(QT_USE_QTMAIN TRUE)
set(QT_USE_QTCORE TRUE)
include(${QT_USE_FILE})

find_package(PCL 1.6 REQUIRED )
add_definitions(${PCL_DEFINITIONS})

include_directories(./include
                      ${OpenCV_INCLUDE_DIRS}
                      ${EIGEN_INCLUDE_DIR}
                      ${PCL_INCLUDE_DIRS}
                      ${QT_LIBRARIES})

link_directories(${OpenCV_LIB_DIR}
		 ${QT_LIBRARY_DIR}
                 ${PCL_LIBRARY_DIRS})
                      
aux_source_directory( src RGBD_TRACKER_SRC )
aux_source_directory( apps RGBD_TRACKER_APPS )

add_library(rgbd_tracker STATIC ${RGBD_TRACKER_SRC})
set_target_properties(rgbd_tracker PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)

add_executable(simple_tracker apps/simple_tracker.cpp)
target_link_libraries( simple_tracker
                       rgbd_tracker
                       ${OpenCV_LIBS}
                       ${QT_LIBRARIES}
                       ${PCL_LIBRARIES})

add_executable(test_optical_flow apps/test_optical_flow.cpp)
target_link_libraries( test_optical_flow
                       rgbd_tracker
                       ${OpenCV_LIBS}
                       ${QT_LIBRARIES})
                       
set_target_properties( simple_tracker PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)
set_target_properties( test_optical_flow PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)
