#include <gtest/gtest.h>

#include <vector>

#include <cv_ext/aligned_mat.h>
#include <cv_ext/memory.h>

#include "tests_utils.h"

using namespace cv_ext;

static void testAlignment(MemoryAlignment align)
{
  cv_ext::AlignedMat m1( align );

  m1.create(cv::Size(1,1),cv::DataType<uchar>::type);
  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m1.data, align));
  ASSERT_EQ(m1.step[0]%align,0);

  cv_ext::AlignedMat m2( 1, 1, cv::DataType<uchar>::type, 255, align );
  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m2.data, align));
  ASSERT_EQ(m2.step[0]%align,0);

  m1 = AlignedMat( 11, 7, cv::DataType<uchar>::type, align );
  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m1.data, align));
  ASSERT_EQ(m1.step[0]%align,0);

  m2.create(cv::Size(200,100),cv::DataType<uchar>::type);
  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m2.data, align));
  ASSERT_EQ(m2.step[0]%align,0);

  m1 = AlignedMat( 11, 7, CV_8UC(3), align );
  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m1.data, align));
  ASSERT_EQ(m1.step[0]%align,0);

  m2.create(cv::Size(200,100),CV_8UC(5));
  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m2.data, align));
  ASSERT_EQ(m2.step[0]%align,0);

  std::vector<AlignedMat> m_vec;
  m_vec.reserve(2);
  for( int i = 0; i < 2; i++ )
  {
    m_vec.emplace_back( 11, 7, cv::DataType<uchar>::type, align );
    ASSERT_TRUE(CV_EXT_IS_ALIGNED(m_vec[i].data, align));
    ASSERT_EQ(m_vec[i].step[0]%align,0);
  }
}

static void testAlignmentWithFunctions(MemoryAlignment align)
{
  cv_ext::AlignedMat m1( 11, 7, cv::DataType<float>::type, align );
  cv::Mat m2( 11, 7, cv::DataType<float>::type );

  fillRandom<float>( m2 );

  m1.copyTo(m2);

  cv::blur(m1,m1,cv::Size(3,3));
  cv::blur(m2,m2,cv::Size(3,3));

  ASSERT_TRUE(CV_EXT_IS_ALIGNED(m1.data, align));
  ASSERT_EQ(m1.step[0]%align,0);
  ASSERT_TRUE(compareMats(m1,m2));
}


TEST (AlignedMatTest, AlignmentTest)
{
  testAlignment(MemoryAlignment::MEM_ALIGN_16);
  testAlignment(MemoryAlignment::MEM_ALIGN_32);
  testAlignment(MemoryAlignment::MEM_ALIGN_64);
  testAlignment(MemoryAlignment::MEM_ALIGN_128);
  testAlignment(MemoryAlignment::MEM_ALIGN_256);
  testAlignment(MemoryAlignment::MEM_ALIGN_512);
}

TEST (AlignedMatTest, AlignmentTestWithFunctions)
{
  testAlignmentWithFunctions(MemoryAlignment::MEM_ALIGN_16);
  testAlignmentWithFunctions(MemoryAlignment::MEM_ALIGN_32);
  testAlignmentWithFunctions(MemoryAlignment::MEM_ALIGN_64);
  testAlignmentWithFunctions(MemoryAlignment::MEM_ALIGN_128);
  testAlignmentWithFunctions(MemoryAlignment::MEM_ALIGN_256);
  testAlignmentWithFunctions(MemoryAlignment::MEM_ALIGN_512);
}