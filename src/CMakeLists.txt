aux_source_directory( . CV_EXT_SRC )

add_library(cv_ext STATIC ${CV_EXT_SRC})
target_link_libraries( cv_ext PUBLIC
                       ${Boost_LIBRARIES}
                       ${OpenCV_LIBS}
                       ${PCL_LIBRARIES}
                       ${CERES_LIBRARIES}
                       ${LIBUUID_LIBRARIES})
target_include_directories( cv_ext PUBLIC
                            ${PROJECT_SOURCE_DIR}/include
                            ${PCL_INCLUDE_DIRS}
                            ${CERES_INCLUDE_DIRS}
                            ${OpenCV_INCLUDE_DIRS}
                            ${Boost_INCLUDE_DIRS}
                            ${EIGEN3_INCLUDE_DIR})
                       
set_target_properties(cv_ext PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})
