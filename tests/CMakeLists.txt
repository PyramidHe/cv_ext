file(GLOB_RECURSE TESTS "*.cpp")

enable_testing()
find_package(GTest REQUIRED)
include_directories(. ${GTEST_INCLUDE_DIRS})

aux_source_directory( . CV_EXT_TEST_SRC )

add_executable(unit_tests ${CV_EXT_TEST_SRC})
target_link_libraries( unit_tests cv_ext ${GTEST_BOTH_LIBRARIES})
set_target_properties( unit_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})