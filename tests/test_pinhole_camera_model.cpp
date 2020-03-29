#include "cv_ext/pinhole_camera_model.h"

#include <gtest/gtest.h>


TEST (PinholeCameraModelTest, PersistenceTest)
{
  cv::Mat_<double> k(3,3), dist_ceoff(8,1);

  k.setTo(0);

  k(0,0) = 999.99;
  k(1,1) = 888.88;
  k(0,2) = 320.11;
  k(1,2) = 199.99;

  double val = 0.0;
  for( int i = 0; i < 8; i++, val += 0.11 )
    dist_ceoff(i,0) = val;

  cv_ext::PinholeCameraModel cm1(k,640,480,dist_ceoff), cm2;

  cm1.writeToFile( "test.yml" );
  cm2.readFromFile( "test.yml" );
  ASSERT_TRUE(cm1 == cm2);
}
