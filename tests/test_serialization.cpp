#include "cv_ext/serialization.h"

#include <gtest/gtest.h>


TEST (SerializationTest, WriteRead3DTransfToFileTest)
{
  cv::Mat_<double> in_r_vec(3,1);
  cv::Mat_<double> in_t_vec(3,1);
  cv::Mat_<double> out_r_vec;
  cv::Mat_<double> out_t_vec;

  in_r_vec.setTo(0.5);
  in_t_vec.setTo(0.4);

  cv_ext::write3DTransf("test_3D_transf.yml", in_r_vec, in_t_vec);
  cv_ext::read3DTransf("test_3D_transf.yml", out_r_vec, out_t_vec);

  cv::Mat diff_r = in_r_vec != out_r_vec;
  cv::Mat diff_t = in_t_vec != out_t_vec;

  ASSERT_TRUE((cv::countNonZero(diff_r) == 0) && (cv::countNonZero(diff_t) == 0));
//  ASSERT_TRUE(true);
}
