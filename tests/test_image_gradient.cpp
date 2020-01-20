#include <gtest/gtest.h>

#include <vector>
#include <cstdlib>
#include <ctime>

#include <cv_ext/image_gradient.h>
#include <cv_ext/memory.h>

#include "tests_utils.h"

using namespace cv_ext;

template < MemoryAlignment _align > static void testAlignment()
{
  const int num_levels = 5;
  cv::Mat m1(cv::Size(317,199), cv::DataType<ushort>::type);
  fillRandom<ushort>(m1);

  cv_ext::BasicImageGradient<_align> ig1( m1, num_levels );
  cv::Mat test_m[5];
  for( int i = 0; i < num_levels; i++ )
  {
    test_m[0] = ig1.getIntensities( i );
    test_m[1] = ig1.getGradientX( i );
    test_m[2] = ig1.getGradientY( i );
    test_m[3] = ig1.getGradientDirections( i );
    test_m[4] = ig1.getGradientMagnitudes( i );
    
    for( auto &m : test_m )
    {
      ASSERT_TRUE(CV_EXT_IS_ALIGNED(m.data, _align));
      ASSERT_EQ(m.step[0]%_align,0);
      ASSERT_TRUE(CV_EXT_IS_ALIGNED(m.data, _align));
      ASSERT_EQ(m.step[0]%_align,0);
    }
  }

//  std::vector< cv_ext::BasicImagePyramid<_align> > pyr_vec;
//  pyr_vec.reserve(2);
//  for( int i = 0; i < 2; i++ )
//    pyr_vec.emplace_back( m, num_levels, -1, true );
//
//  for( int i = 0; i < 2; i++ )
//  {
//    for( int j = 0; j < num_levels; j++ )
//    {
//      ASSERT_TRUE(CV_EXT_IS_ALIGNED(pyr_vec[i][j].data, _align));
//      ASSERT_EQ(pyr_vec[i][j].step[0]%_align,0);
//    }
//  }
}

TEST (ImageGradientTest, AlignmentTest)
{
  testAlignment<MemoryAlignment::MEM_ALIGN_16>();
  testAlignment<MemoryAlignment::MEM_ALIGN_32>();
  testAlignment<MemoryAlignment::MEM_ALIGN_64>();
  testAlignment<MemoryAlignment::MEM_ALIGN_128>();
  testAlignment<MemoryAlignment::MEM_ALIGN_256>();
  testAlignment<MemoryAlignment::MEM_ALIGN_512>();
}