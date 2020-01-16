#include <gtest/gtest.h>

#include <cv_ext/image_tensor.h>
#include <cv_ext/memory.h>

#include "tests_utils.h"

using namespace cv_ext;

static void testAlignment(MemoryAlignment align)
{
  const int depth = 7;

  cv_ext::ImageTensor tens1( 317, 199,  depth, cv::DataType<float>::type, align ), tens2;
  tens2.create(1023, 769,  depth, cv::DataType<float>::type, align );

  for( int i = 0; i < depth; i++ )
  {
    ASSERT_TRUE(CV_EXT_IS_ALIGNED(tens1[i].data, align));
    ASSERT_EQ(tens1[i].step[0]%align,0);
    ASSERT_TRUE(CV_EXT_IS_ALIGNED(tens2[i].data, align));
    ASSERT_EQ(tens2[i].step[0]%align,0);
  }
}

TEST (ImageTensorTest, AlignmentTest)
{
  testAlignment(MemoryAlignment::MEM_ALIGN_16);
  testAlignment(MemoryAlignment::MEM_ALIGN_32);
  testAlignment(MemoryAlignment::MEM_ALIGN_64);
  testAlignment(MemoryAlignment::MEM_ALIGN_128);
  testAlignment(MemoryAlignment::MEM_ALIGN_256);
  testAlignment(MemoryAlignment::MEM_ALIGN_512);
}
