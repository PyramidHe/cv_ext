#include <gtest/gtest.h>

#include <vector>
#include <cstdlib>
#include <ctime>

#include <cv_ext/image_gradient.h>
#include <cv_ext/memory.h>
#include <cv_ext/interpolations.h>

#include "tests_utils.h"

using namespace cv_ext;

template < MemoryAlignment _align > static void testAlignment()
{
  const int num_levels = 5, vec_size = 3;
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

  cv::Mat tmp_m = ig1.getIntensities( 0 );
  cv_ext::BasicImageGradient<_align> ig2;
  ig2.create( tmp_m, num_levels, 1.33, true, true, false );

  for( int i = 0; i < num_levels; i++ )
  {
    test_m[0] = ig2.getIntensities( i );
    test_m[1] = ig2.getGradientX( i );
    test_m[2] = ig2.getGradientY( i );
    test_m[3] = ig2.getGradientDirections( i );
    test_m[4] = ig2.getGradientMagnitudes( i );

    for( auto &m : test_m )
    {
      ASSERT_TRUE(CV_EXT_IS_ALIGNED(m.data, _align));
      ASSERT_EQ(m.step[0]%_align,0);
      ASSERT_TRUE(CV_EXT_IS_ALIGNED(m.data, _align));
      ASSERT_EQ(m.step[0]%_align,0);
    }
  }

  std::vector< cv_ext::BasicImageGradient<_align> > ig_vec;
  ig_vec.reserve(vec_size);
  for( int i = 0; i < vec_size; i++ )
    ig_vec.emplace_back( m1, num_levels );

  for( int i = 0; i < vec_size; i++ )
  {
    for( int j = 0; j < num_levels; j++ )
    {
      test_m[0] = ig_vec[i].getIntensities( j );
      test_m[1] = ig_vec[i].getGradientX( j );
      test_m[2] = ig_vec[i].getGradientY( j );
      test_m[3] = ig_vec[i].getGradientDirections( j );
      test_m[4] = ig_vec[i].getGradientMagnitudes( j );

      for( auto &m : test_m )
      {
        ASSERT_TRUE(CV_EXT_IS_ALIGNED(m.data, _align));
        ASSERT_EQ(m.step[0]%_align,0);
        ASSERT_TRUE(CV_EXT_IS_ALIGNED(m.data, _align));
        ASSERT_EQ(m.step[0]%_align,0);
      }
    }
  }
}


template < typename _T > static void testOperators()
{
  const cv::Size im_size(1024,768);
  cv::Mat input_m(im_size, cv::DataType<_T>::type);
  fillRandom<_T>(input_m);
  ImageGradient ig;
  ig.create(input_m,1,0.0,false, true );
  cv::Mat_<float> m, dx,dy,grad_d, grad_o, grad_m;
  input_m.convertTo(m, CV_32F );
  cv::Sobel(m,dx,CV_32F,1,0);
  cv::Sobel(m,dy,CV_32F,0,1);

  ASSERT_TRUE(identicalMats(ig.getGradientX(),dx));
  ASSERT_TRUE(identicalMats(ig.getGradientY(),dy));

  ig.create(m,1,0.0,true, true );

  cv::Scharr(m,dx,CV_32F,1,0);
  cv::Scharr(m,dy,CV_32F,0,1);

  ASSERT_TRUE(identicalMats(ig.getGradientX(),dx));
  ASSERT_TRUE(identicalMats(ig.getGradientY(),dy));

  grad_d.create(im_size);
  for( int r = 0; r < im_size.height; r++ )
  {
    for( int c = 0; c < im_size.width; c++ )
    {
      float vx = dx.at<float>(r,c), vy = dy.at<float>(r,c);
      if( vx == 0.0f && vy == 0.0f )
        grad_d.at<float>(r,c) = 0.0f;
      else
        grad_d.at<float>(r,c) = atan(vy/vx);
    }
  }

  ASSERT_TRUE(identicalMats(ig.getGradientDirections(),grad_d));

  grad_o.create(im_size);
  for( int r = 0; r < im_size.height; r++ )
  {
    for( int c = 0; c < im_size.width; c++ )
    {
      float vx = dx.at<float>(r,c), vy = dy.at<float>(r,c);
      if( vx == 0.0f && vy == 0.0f )
        grad_o.at<float>(r,c) = 0.0f;
      else
        grad_o.at<float>(r,c) = atan2(vy, vx);
    }
  }

  ASSERT_TRUE(identicalMats(ig.getGradientOrientations(),grad_o));
  
  grad_m = cv::abs(dx) + cv::abs(dy);
  cv::normalize(grad_m, grad_m, 0, 1.0, cv::NORM_MINMAX, cv::DataType<float>::type);

  ASSERT_TRUE(identicalMats(ig.getGradientMagnitudes(),grad_m));

  ig.create(m,1,0.0,true, false );

  ASSERT_TRUE(identicalMats(ig.getGradientX(),dx));
  ASSERT_TRUE(identicalMats(ig.getGradientY(),dy));
  cv::magnitude(dx, dy, grad_m );
  cv::normalize(grad_m, grad_m, 0, 1.0, cv::NORM_MINMAX, cv::DataType<float>::type);

  ASSERT_TRUE(identicalMats(ig.getGradientMagnitudes(),grad_m));

  const int num_pts = 1000;
  std::vector<cv::Point2f> coords( num_pts );
  for( auto &c : coords )
  {
    c.x = 2 + (im_size.width - 5)*static_cast<float>(rand())/RAND_MAX;
    c.y = 2 + (im_size.height - 5)*static_cast<float>(rand())/RAND_MAX;
  }

  std::vector<float> nn_vals, li_vals, ci_vals;

  nn_vals = ig.getGradientMagnitudes(coords, 0, cv_ext::INTERP_NEAREST_NEIGHBOR);
  li_vals = ig.getGradientMagnitudes(coords, 0, cv_ext::INTERP_BILINEAR);
  ci_vals = ig.getGradientMagnitudes(coords, 0, cv_ext::INTERP_BICUBIC);

  for( int i = 0; i < num_pts; i++ )
  {
    ASSERT_TRUE( nn_vals[i] == cv_ext::getPix<float>( grad_m, coords[i].x, coords[i].y ) );
    ASSERT_TRUE( li_vals[i] == cv_ext::bilinearInterp<float>( grad_m, coords[i].x, coords[i].y ) );
    ASSERT_TRUE( ci_vals[i] == cv_ext::bicubicInterp<float>( grad_m, coords[i].x, coords[i].y ) );
  }
}

TEST (ImageGradientTest, OperatorsTest)
{
  testOperators<uchar>();
  testOperators<ushort >();
  testOperators<float>();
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