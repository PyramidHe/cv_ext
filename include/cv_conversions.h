#ifndef CV_CONVERSIONS_H
#define CV_CONVERSIONS_H

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

namespace cv_conv
{
  template <typename T> inline void exp2RotMat( cv::Mat &r_vec, cv::Mat &r_mat )
  {
    cv::Mat tmp_r_vec = cv::Mat_<T>(r_vec);
    cv::Rodrigues(tmp_r_vec, r_mat );
  }

  template <typename T> inline void exp2RotMat( cv::Mat &r_vec, 
                                                Eigen::Matrix<T, 3, 3> &r_mat )
  {
    cv::Mat tmp_r_vec = cv::Mat_<T>(r_vec), tmp_r_mat;
    cv::Rodrigues(r_vec, tmp_r_mat );
    
    r_mat << tmp_r_mat.at<T>(0,0), tmp_r_mat.at<T>(0,1), tmp_r_mat.at<T>(0,2),
             tmp_r_mat.at<T>(1,0), tmp_r_mat.at<T>(1,1), tmp_r_mat.at<T>(1,2),
             tmp_r_mat.at<T>(2,0), tmp_r_mat.at<T>(2,1), tmp_r_mat.at<T>(2,2);
  }
  
  
  template <typename T> inline void rotMat2Exp( cv::Mat &r_mat, cv::Mat &r_vec )
  {
    cv::Mat tmp_r_mat = cv::Mat_<T>(r_mat);
    cv::Rodrigues(tmp_r_mat, r_vec );
  }

  template <typename T> inline void rotMat2Exp( Eigen::Matrix<T, 3, 3> &r_mat, 
                                                cv::Mat &r_vec )
  {
    cv::Mat tmp_r_mat = (cv::Mat_< T >(3, 3)
                          <<r_mat(0,0), r_mat(0,1), r_mat(0,2), 
                            r_mat(1,0), r_mat(1,1), r_mat(1,2), 
                            r_mat(2,0), r_mat(2,1), r_mat(2,2));
    cv::Rodrigues(r_mat, r_vec );
  }
  
  template <typename T> inline void exp2TransfMat( cv::Mat &r_vec, cv::Mat &t_vec, cv::Mat &g_mat )
  {
    cv::Mat tmp_t_vec = cv::Mat_<T>(t_vec), r_mat;
    exp2RotMat<T>( r_vec, r_mat );
    
    g_mat = (cv::Mat_< T >(4, 4) 
              << r_mat.at<T>(0,0), r_mat.at<T>(0,1), r_mat.at<T>(0,2), tmp_t_vec.at<T>(0,0),
                 r_mat.at<T>(1,0), r_mat.at<T>(1,1), r_mat.at<T>(1,2), tmp_t_vec.at<T>(1,0),
                 r_mat.at<T>(2,0), r_mat.at<T>(2,1), r_mat.at<T>(2,2), tmp_t_vec.at<T>(2,0),
                 0,                0,                0,                1);
  }

  template <typename T> inline void exp2TransfMat( cv::Mat &r_vec, cv::Mat &t_vec, 
                                                   Eigen::Matrix<T, 4, 4> &g_mat )
  {
    cv::Mat tmp_t_vec = cv::Mat_<T>(t_vec), r_mat;
    exp2RotMat<T>( r_vec, r_mat );
    
    g_mat << r_mat.at<T>(0,0), r_mat.at<T>(0,1), r_mat.at<T>(0,2), tmp_t_vec.at<T>(0,0),
             r_mat.at<T>(1,0), r_mat.at<T>(1,1), r_mat.at<T>(1,2), tmp_t_vec.at<T>(1,0),
             r_mat.at<T>(2,0), r_mat.at<T>(2,1), r_mat.at<T>(2,2), tmp_t_vec.at<T>(2,0),
             0,                0,                0,                1;
  }
  
  template <typename T> inline void transfMat2Exp( cv::Mat &g_mat, cv::Mat &r_vec, cv::Mat &t_vec )
  {
    cv::Mat tmp_g_mat = cv::Mat_<T>(g_mat);
    cv::Mat r_mat = (cv::Mat_< T >(3, 3) 
                      << tmp_g_mat.at<T>(0,0), tmp_g_mat.at<T>(0,1), tmp_g_mat.at<T>(0,2),
                         tmp_g_mat.at<T>(1,0), tmp_g_mat.at<T>(1,1), tmp_g_mat.at<T>(1,2),
                         tmp_g_mat.at<T>(2,0), tmp_g_mat.at<T>(2,1), tmp_g_mat.at<T>(2,2));
              
    rotMat2Exp<T>(r_mat, r_vec);
    t_vec = (cv::Mat_< T >(3, 1)<<tmp_g_mat.at<T>(0,3), tmp_g_mat.at<T>(1,3), tmp_g_mat.at<T>(2,3));
  }

  template <typename T> inline void transfMat2Exp( Eigen::Matrix<T, 4, 4>  &g_mat, 
                                                   cv::Mat &r_vec, cv::Mat &t_vec )
  {
    cv::Mat r_mat = (cv::Mat_< T >(3, 3) 
                      << g_mat(0,0), g_mat(0,1), g_mat(0,2),
                         g_mat(1,0), g_mat(1,1), g_mat(1,2),
                         g_mat(2,0), g_mat(2,1), g_mat(2,2));
              
    rotMat2Exp<T>(r_mat, r_vec);
    t_vec = (cv::Mat_< T >(3, 1)<<g_mat(0,3), g_mat(1,3), g_mat(2,3));
  }
};

#endif // CV_CONVERSIONS_H
