#ifndef CV_CONVERSIONS_H
#define CV_CONVERSIONS_H

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <cstdio>
#include <boost/concept_check.hpp>

namespace cv_conv
{
  template <typename T, int ROWS, int COLS> inline void openCv2Eigen( const cv::Mat_<T> &cv_mat, 
                                                              Eigen::Matrix<T, ROWS, COLS> &eigen_mat )
  {
    if( cv_mat.rows != ROWS || cv_mat.cols != COLS )
      throw std::invalid_argument("Input matrix has wrong size");
    
    for(int r = 0; r < ROWS; r++)
      for(int c = 0; c < COLS; c++)
        eigen_mat(r,c) = cv_mat(r,c);
  }
  
  template <typename T, int ROWS, int COLS> inline void eigen2openCv( const Eigen::Matrix<T, ROWS, COLS> &eigen_mat,
                                                                      cv::Mat_<T> &cv_mat )
  {
    cv_mat = cv::Mat_<T>(ROWS,COLS);
    
    for(int r = 0; r < ROWS; r++)
      for(int c = 0; c < COLS; c++)
        cv_mat(r,c) = eigen_mat(r,c);
  }
  
  template <typename T> inline void exp2RotMat( const cv::Mat &r_vec, cv::Mat &r_mat )
  {
    if( r_vec.rows < 3 )
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T>tmp_r_vec(r_vec);
    cv::Rodrigues(tmp_r_vec, r_mat );
  }

  template <typename T> inline void exp2RotMat( const cv::Vec<T, 3> &r_vec, cv::Mat &r_mat )
  {
    cv::Mat_<T>tmp_r_vec(r_vec);
    cv::Rodrigues(tmp_r_vec, r_mat );
  }
  
  template <typename T> inline void exp2RotMat( const cv::Mat &r_vec, 
                                                Eigen::Matrix<T, 3, 3> &r_mat )
  {
    if( r_vec.rows < 3 )
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T>tmp_r_vec(r_vec), tmp_r_mat;
    cv::Rodrigues(tmp_r_vec, tmp_r_mat );
    openCv2Eigen<T, 3, 3>( tmp_r_mat, r_mat );
  }

  template <typename T> inline void exp2RotMat( const cv::Vec<T, 3> &r_vec, 
                                                Eigen::Matrix<T, 3, 3> &r_mat)
  {
    cv::Mat_<T>tmp_r_vec(r_vec), tmp_r_mat;
    cv::Rodrigues(tmp_r_vec, tmp_r_mat );
    openCv2Eigen<T, 3, 3>( tmp_r_mat, r_mat );
  }
  
  template <typename T> inline void rotMat2Exp( const cv::Mat &r_mat, cv::Mat &r_vec )
  {
    if( r_mat.rows < 3 || r_mat.cols < 3)
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T>tmp_r_mat(r_mat);
    cv::Rodrigues(tmp_r_mat, r_vec );
  }

  template <typename T> inline void rotMat2Exp( const cv::Mat &r_mat, cv::Vec<T, 3> &r_vec )
  {
    if( r_mat.rows < 3 || r_mat.cols < 3)
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T>tmp_r_mat(r_mat), tmp_r_vec;
    cv::Rodrigues(tmp_r_mat, tmp_r_vec );
    r_vec[0] = tmp_r_vec(0); r_vec[1] = tmp_r_vec(1); r_vec[2] = tmp_r_vec(2);
  }
  
  template <typename T> inline void rotMat2Exp( const Eigen::Matrix<T, 3, 3> &r_mat, 
                                                cv::Mat &r_vec )
  {
    cv::Mat_<T> tmp_r_mat;
    eigen2openCv<T, 3, 3>(r_mat, tmp_r_mat);
    cv::Rodrigues(tmp_r_mat, r_vec );
  }
  
  template <typename T> inline void rotMat2Exp( const Eigen::Matrix<T, 3, 3> &r_mat, 
                                                cv::Vec<T, 3> &r_vec )
  {
    cv::Mat_<T> tmp_r_vec;
    rotMat2Exp<T>( r_mat, tmp_r_vec );
    r_vec[0] = tmp_r_vec(0); r_vec[1] = tmp_r_vec(1); r_vec[2] = tmp_r_vec(2);
  }
  
  template <typename T> inline void exp2TransfMat( const cv::Mat &r_vec, 
                                                   const cv::Mat &t_vec, 
                                                   cv::Mat &g_mat )
  {
    if( r_vec.rows < 3 || t_vec.rows < 3)
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T> tmp_t_vec(t_vec), r_mat;
    exp2RotMat<T>( r_vec, r_mat );
    
    g_mat = (cv::Mat_< T >(4, 4) 
              << r_mat(0,0), r_mat(0,1), r_mat(0,2), tmp_t_vec(0,0),
                 r_mat(1,0), r_mat(1,1), r_mat(1,2), tmp_t_vec(1,0),
                 r_mat(2,0), r_mat(2,1), r_mat(2,2), tmp_t_vec(2,0),
                 0,          0,          0,          1);
  }

  template <typename T> inline void exp2TransfMat( const cv::Vec<T, 3> &r_vec, 
                                                   const cv::Vec<T, 3> &t_vec, 
                                                   cv::Mat &g_mat )
  {
    cv::Mat_<T> tmp_r_vec(r_vec), tmp_t_vec(t_vec);
    exp2TransfMat<T>( tmp_r_vec, tmp_t_vec, g_mat );
  }
  
  template <typename T> inline void exp2TransfMat( const cv::Mat &r_vec, 
                                                   const cv::Mat &t_vec, 
                                                   Eigen::Matrix<T, 4, 4> &g_mat )
  {
    if(r_vec.rows < 3 || t_vec.rows < 3 )
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T> tmp_t_vec(t_vec), r_mat;
    exp2RotMat<T>( r_vec, r_mat );
    
    g_mat << r_mat(0,0), r_mat(0,1), r_mat(0,2), tmp_t_vec(0,0),
             r_mat(1,0), r_mat(1,1), r_mat(1,2), tmp_t_vec(1,0),
             r_mat(2,0), r_mat(2,1), r_mat(2,2), tmp_t_vec(2,0),
             0,          0,          0,          1;
  }

  template <typename T> inline void exp2TransfMat( const cv::Vec<T, 3> &r_vec, 
                                                   const cv::Vec<T, 3> &t_vec, 
                                                   Eigen::Matrix<T, 4, 4> &g_mat )
  {
    cv::Mat_<T>tmp_r_vec(r_vec), tmp_t_vec(t_vec);
    exp2TransfMat<T>( tmp_r_vec, tmp_t_vec, g_mat );
  }
  
  template <typename T> inline void transfMat2Exp( const cv::Mat &g_mat, 
                                                   cv::Mat &r_vec, cv::Mat &t_vec )
  {
    if( g_mat.rows < 4 || g_mat.cols < 4)
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T> tmp_g_mat(g_mat);
    cv::Mat_< T > r_mat = (cv::Mat_< T >(3, 3) 
                        << tmp_g_mat(0,0), tmp_g_mat(0,1), tmp_g_mat(0,2),
                           tmp_g_mat(1,0), tmp_g_mat(1,1), tmp_g_mat(1,2),
                           tmp_g_mat(2,0), tmp_g_mat(2,1), tmp_g_mat(2,2));
              
    rotMat2Exp<T>(r_mat, r_vec);
    t_vec = (cv::Mat_< T >(3, 1)<<tmp_g_mat(0,3), tmp_g_mat(1,3), tmp_g_mat(2,3));
  }
  
  template <typename T> inline void transfMat2Exp( const cv::Mat &g_mat, 
                                                   cv::Vec<T, 3> &r_vec, 
                                                   cv::Vec<T, 3> &t_vec )
  {
    if( g_mat.rows < 4 || g_mat.cols < 4)
      throw std::invalid_argument("Input matrix has wrong size");
    
    cv::Mat_<T> tmp_r_vec, tmp_t_vec;
    transfMat2Exp<T>( g_mat, tmp_r_vec, tmp_t_vec );
    r_vec[0] = tmp_r_vec(0); r_vec[1] = tmp_r_vec(1); r_vec[2] = tmp_r_vec(2);
    t_vec[0] = tmp_t_vec(0); t_vec[1] = tmp_t_vec(1); t_vec[2] = tmp_t_vec(2);
  }  

  template <typename T> inline void transfMat2Exp( const Eigen::Matrix<T, 4, 4>  &g_mat, 
                                                   cv::Mat &r_vec, cv::Mat &t_vec )
  {
    cv::Mat_< T > r_mat = (cv::Mat_< T >(3, 3) 
                        << g_mat(0,0), g_mat(0,1), g_mat(0,2),
                           g_mat(1,0), g_mat(1,1), g_mat(1,2),
                           g_mat(2,0), g_mat(2,1), g_mat(2,2));
              
    rotMat2Exp<T>(r_mat, r_vec);
    t_vec = (cv::Mat_< T >(3, 1)<<g_mat(0,3), g_mat(1,3), g_mat(2,3));
  }
  
  template <typename T> inline void transfMat2Exp( const Eigen::Matrix<T, 4, 4>  &g_mat, 
                                                   cv::Vec<T, 3> &r_vec, 
                                                   cv::Vec<T, 3> &t_vec )
  {
    cv::Mat_<T> tmp_r_vec, tmp_t_vec;
    transfMat2Exp<T>( g_mat, tmp_r_vec, tmp_t_vec );
    r_vec[0] = tmp_r_vec(0); r_vec[1] = tmp_r_vec(1); r_vec[2] = tmp_r_vec(2);
    t_vec[0] = tmp_t_vec(0); t_vec[1] = tmp_t_vec(1); t_vec[2] = tmp_t_vec(2);
  }
  
  inline void testCvConv()
  { 
    cv::Vec<float, 3> vf_r_vec_init, vf_t_vec_init, vf_r_vec, vf_t_vec;
    cv::Vec<double, 3> vd_r_vec_init, vd_t_vec_init, vd_r_vec, vd_t_vec;
    
    static CvRNG rng = cvRNG();
    vd_r_vec_init[0] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vd_r_vec_init[1] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vd_r_vec_init[2] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    
    vf_r_vec_init[0] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vf_r_vec_init[1] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vf_r_vec_init[2] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);

    vf_r_vec = vf_r_vec_init;
    vd_r_vec = vd_r_vec_init;
    
    cv::Mat cvf_r_vec, cvf_t_vec, cvf_r_mat, cvf_g_mat, 
            cvd_r_vec, cvd_t_vec, cvd_r_mat, cvd_g_mat;
    Eigen::Matrix<float, 3, 3> eigenf_r_mat;
    Eigen::Matrix<double, 3, 3> eigend_r_mat;
    Eigen::Matrix<float, 4, 4> eigenf_g_mat;
    Eigen::Matrix<double, 4, 4> eigend_g_mat;
    
    // cv::vec -> cv::Mat
    exp2RotMat<float>( vf_r_vec, cvf_r_mat );
    exp2RotMat<double>( vd_r_vec, cvd_r_mat );
    
    // cv::Mat -> cv::Vec
    rotMat2Exp<float>( cvf_r_mat, vf_r_vec );
    rotMat2Exp<double>( cvd_r_mat, vd_r_vec );    
    
    // cv::Vec -> Eigen::Matrix
    exp2RotMat<float>( vf_r_vec, eigenf_r_mat );
    exp2RotMat<double>( vd_r_vec, eigend_r_mat );

    // Eigen::Matrix -> cv::vec
    rotMat2Exp<float>( eigenf_r_mat, vf_r_vec );
    rotMat2Exp<double>( eigend_r_mat, vd_r_vec );

    // cv::vec -> cv::Mat
    exp2RotMat<float>( vf_r_vec, cvf_r_mat );
    exp2RotMat<double>( vd_r_vec, cvd_r_mat );
    
    // cv::Mat -> cv::Mat
    rotMat2Exp<float>( cvf_r_mat, cvf_r_vec );
    rotMat2Exp<double>( cvd_r_mat, cvd_r_vec );
    
    // cv::Mat -> Eigen::Matrix
    exp2RotMat<float>( cvf_r_vec, eigenf_r_mat );
    exp2RotMat<double>( cvd_r_vec, eigend_r_mat );
    
    // Eigen::Matrix -> cv::Mat
    rotMat2Exp<float>( eigenf_r_mat, cvf_r_vec );
    rotMat2Exp<double>( eigend_r_mat, cvd_r_vec );    

    // cv::Mat -> cv::Mat
    exp2RotMat<float>( cvf_r_vec , cvf_r_mat );
    exp2RotMat<double>( cvd_r_vec , cvd_r_mat );

    // cv::Mat -> cv::Vec
    rotMat2Exp<float>( cvf_r_mat, vf_r_vec );
    rotMat2Exp<double>( cvd_r_mat, vd_r_vec );    

    
    if(fabs(vf_r_vec[0] - vf_r_vec_init[0]) > 1e-7 ||
       fabs(vf_r_vec[1] - vf_r_vec_init[1]) > 1e-7 ||
       fabs(vf_r_vec[2] - vf_r_vec_init[2]) > 1e-7)
    {
      printf("rotMat2Exp/exp2RotMat : Residuals float: %.12f %.12f %.12f\n",
            fabs(vf_r_vec[0] - vf_r_vec_init[0]),
            fabs(vf_r_vec[1] - vf_r_vec_init[1]),
            fabs(vf_r_vec[2] - vf_r_vec_init[2]));
    }
    
    if(fabs(vd_r_vec[0] - vd_r_vec_init[0]) > 1e-12 ||
       fabs(vd_r_vec[1] - vd_r_vec_init[1]) > 1e-12 ||
       fabs(vd_r_vec[2] - vd_r_vec_init[2]) > 1e-12)
    {
      printf("rotMat2Exp/exp2RotMat : Residuals double: %.20f %.20f %.20f\n",
            fabs(vd_r_vec[0] - vd_r_vec_init[0]),
            fabs(vd_r_vec[1] - vd_r_vec_init[1]),
            fabs(vd_r_vec[2] - vd_r_vec_init[2]));
    }
    
    vd_r_vec_init[0] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vd_r_vec_init[1] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vd_r_vec_init[2] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);

    vd_t_vec_init[0] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vd_t_vec_init[1] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vd_t_vec_init[2] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    
    vf_r_vec_init[0] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vf_r_vec_init[1] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vf_r_vec_init[2] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);

    vf_t_vec_init[0] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vf_t_vec_init[1] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);
    vf_t_vec_init[2] = (cvRandReal(&rng) > 0.5?1:-1)*cvRandReal(&rng);

    vf_r_vec = vf_r_vec_init;
    vf_t_vec = vf_t_vec_init;
    vd_r_vec = vd_r_vec_init; 
    vd_t_vec = vd_t_vec_init;

    // cv::vec -> cv::Mat
    exp2TransfMat<float>( vf_r_vec, vf_t_vec, cvf_g_mat );
    exp2TransfMat<double>( vd_r_vec, vd_t_vec, cvd_g_mat );
    
    // cv::Mat -> cv::Vec
    transfMat2Exp<float>( cvf_g_mat, vf_r_vec, vf_t_vec );
    transfMat2Exp<double>( cvd_g_mat, vd_r_vec, vd_t_vec );    
    
    // cv::Vec -> Eigen::Matrix
    exp2TransfMat<float>( vf_r_vec, vf_t_vec, eigenf_g_mat );
    exp2TransfMat<double>( vd_r_vec, vd_t_vec, eigend_g_mat );

    // Eigen::Matrix -> cv::vec
    transfMat2Exp<float>( eigenf_g_mat, vf_r_vec, vf_t_vec );
    transfMat2Exp<double>( eigend_g_mat, vd_r_vec, vd_t_vec );

    // cv::vec -> cv::Mat
    exp2TransfMat<float>( vf_r_vec, vf_t_vec, cvf_g_mat );
    exp2TransfMat<double>( vd_r_vec, vd_t_vec, cvd_g_mat );
    
    // cv::Mat -> cv::Mat
    transfMat2Exp<float>( cvf_g_mat, cvf_r_vec, cvf_t_vec );
    transfMat2Exp<double>( cvd_g_mat, cvd_r_vec, cvd_t_vec );
    
    // cv::Mat -> Eigen::Matrix
    exp2TransfMat<float>( cvf_r_vec, cvf_t_vec, eigenf_g_mat );
    exp2TransfMat<double>( cvd_r_vec, cvd_t_vec, eigend_g_mat );
    
    // Eigen::Matrix -> cv::Mat
    transfMat2Exp<float>( eigenf_g_mat, cvf_r_vec, cvf_t_vec );
    transfMat2Exp<double>( eigend_g_mat, cvd_r_vec, cvd_t_vec );    

    // cv::Mat -> cv::Mat
    exp2TransfMat<float>( cvf_r_vec, cvf_t_vec, cvf_g_mat );
    exp2TransfMat<double>( cvd_r_vec, cvd_t_vec, cvd_g_mat );

    // cv::Mat -> cv::Vec
    transfMat2Exp<float>( cvf_g_mat, vf_r_vec, vf_t_vec );
    transfMat2Exp<double>( cvd_g_mat, vd_r_vec, vd_t_vec );        
    
    if(fabs(vf_r_vec[0] - vf_r_vec_init[0]) > 1e-7 ||
       fabs(vf_r_vec[1] - vf_r_vec_init[1]) > 1e-7 ||
       fabs(vf_r_vec[2] - vf_r_vec_init[2]) > 1e-7 ||
       fabs(vf_t_vec[0] - vf_t_vec_init[0]) > 1e-7 ||
       fabs(vf_t_vec[1] - vf_t_vec_init[1]) > 1e-7 ||
       fabs(vf_t_vec[2] - vf_t_vec_init[2]) > 1e-7)
    {
      printf("transfMat2Exp : Residuals float: %.12f %.12f %.12f %.12f %.12f %.12f\n",
            fabs(vf_r_vec[0] - vf_r_vec_init[0]),
            fabs(vf_r_vec[1] - vf_r_vec_init[1]),
            fabs(vf_r_vec[2] - vf_r_vec_init[2]),
            fabs(vf_t_vec[0] - vf_t_vec_init[0]),
            fabs(vf_t_vec[1] - vf_t_vec_init[1]),
            fabs(vf_t_vec[2] - vf_t_vec_init[2]));
    }
    
    if(fabs(vd_r_vec[0] - vd_r_vec_init[0]) > 1e-12 ||
       fabs(vd_r_vec[1] - vd_r_vec_init[1]) > 1e-12 ||
       fabs(vd_r_vec[2] - vd_r_vec_init[2]) > 1e-12 ||
       fabs(vd_t_vec[0] - vd_t_vec_init[0]) > 1e-12 ||
       fabs(vd_t_vec[1] - vd_t_vec_init[1]) > 1e-12 ||
       fabs(vd_t_vec[2] - vd_t_vec_init[2]) > 1e-12)
    {
      printf("transfMat2Exp : Residuals double: %.20f %.20f %.20f %.20f %.20f %.20f\n",
            fabs(vd_r_vec[0] - vd_r_vec_init[0]),
            fabs(vd_r_vec[1] - vd_r_vec_init[1]),
            fabs(vd_r_vec[2] - vd_r_vec_init[2]),
            fabs(vd_t_vec[0] - vd_t_vec_init[0]),
            fabs(vd_t_vec[1] - vd_t_vec_init[1]),
            fabs(vd_t_vec[2] - vd_t_vec_init[2]));
    }
  }
};

#endif // CV_CONVERSIONS_H
