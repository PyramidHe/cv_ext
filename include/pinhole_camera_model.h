#pragma once

#include <limits>
#include <stdexcept>
#include <opencv2/opencv.hpp>
#include "ceres/rotation.h"

namespace cv_ext
{
/**
 * @brief PinholeCameraModel represents a Pinhole model camera. It stores 
 *        the camera intrinsic parameters and it provides functions for point distortion and
 *        undistortion, planar projection and unprojection, ...
 */
class PinholeCameraModel
{
public:
  /**
   * @brief Constructor: just checks and stores inputs
   * 
   * @param camera_matrix Linear intrinsic parameters of the camera: it is a 3 by 3 matrix
   * @param img_width Width in pixel of the image 
   * @param img_height Height in pixel of the image
   * @param size_scale_factor The scale factor of the image
   *                          The camera matrix and the image size will be scaled accordling.
   * @param dist_coeff Distortion coefficients, i.e. non-linear intrinsic parameters 
   *                   of the camera: it could be a 4 to 8 by 1 matrix
   * 
   */
  PinholeCameraModel( const cv::Mat &camera_matrix, int img_width, int img_height,
                      double size_scale_factor = 1.0, const cv::Mat &dist_coeff = cv::Mat() ) :
    img_width_(img_width/size_scale_factor), img_height_(img_height/size_scale_factor)
  {
    if( img_width <= 0 || img_height <= 0 )
      throw std::invalid_argument("PinholeCameraModel::img_width and img_height must be > 0");
      
    if( camera_matrix.channels() != 1 || 
        camera_matrix.rows != 3 || camera_matrix.cols != 3 || 
        ( !dist_coeff.empty() && (dist_coeff.channels() != 1 ||
          dist_coeff.rows < 4 || dist_coeff.cols != 1 )))
      throw std::invalid_argument("PinholeCameraModel::camera_matrix or dist_coeff wrong size");

    cv::Mat_<double>tmp_cam_mat(camera_matrix);
    
    fx_ = tmp_cam_mat(0,0)/size_scale_factor; 
    fy_ = tmp_cam_mat(1,1)/size_scale_factor;
    cx_ = tmp_cam_mat(0,2)/size_scale_factor; 
    cy_ = tmp_cam_mat(1,2)/size_scale_factor;
    
    has_dist_coeff_ = !dist_coeff.empty();
    dist_px_ = dist_py_ = dist_k0_ = dist_k1_ = dist_k2_ = dist_k3_ = dist_k4_ = dist_k5_ = 0;
    
    if( has_dist_coeff_ )
    {
      cv::Mat_<double>tmp_dist_coeff(dist_coeff);

      dist_k0_ = tmp_dist_coeff(0,0);
      dist_k1_ = tmp_dist_coeff(1,0); 
      dist_px_ = tmp_dist_coeff(2,0);
      dist_py_ = tmp_dist_coeff(3,0);
      
      if( tmp_dist_coeff.rows > 4 )
        dist_k2_ = tmp_dist_coeff(4,0);
      if( tmp_dist_coeff.rows > 5 )
        dist_k3_ = tmp_dist_coeff(5,0);
      if( tmp_dist_coeff.rows > 6 )
        dist_k4_ = tmp_dist_coeff(6,0);
      if( tmp_dist_coeff.rows > 7 )
        dist_k5_ = tmp_dist_coeff(7,0);      
    }
  }
  
  //! @brief True if distortion coefficients are not zero
  inline bool hasDistCoeff() const { return has_dist_coeff_; };

  //! @brief Provide the (scaled) image width  
  inline int imgWidth() const { return img_width_; };
  //! @brief Provide the (scaled) image height
  inline int imgHeight() const { return img_height_; };
  
  //! @brief Provide the (scaled) size (width, height) of the image 
  cv::Size getImageSize() const { return cv::Size(img_width_, img_height_); };
  
  //! @brief Provide the (scaled) X focal lenght 
  inline const double &fx() const { return fx_; };
  //! @brief Provide the (scaled) Y focal lenght 
  inline const double &fy() const { return fy_; };
  //! @brief Provide the (scaled) X coordinate of the projection center
  inline const double &cx() const { return cx_; };
  //! @brief Provide the (scaled) y coordinate of the projection center
  inline const double &cy() const { return cy_; };

  //! @brief Provide the 3 by 3 camera matrix
  cv::Mat getCameraMatrix() const { return (cv::Mat_<double>(3,3)  << fx_, 0, cx_, 0, 
                                                                      fy_, cy_, 
                                                                      0, 0, 1); };
                                                                      
  //! @brief Provide the distortion coefficient Px
  inline const double &distPx() const { return dist_px_; };
  //! @brief Provide the distortion coefficient Py
  inline const double &distPy() const { return dist_py_; };
  
  //! @brief Provide the distortion coefficient K0
  inline const double &distK0() const { return dist_k0_; };
  //! @brief Provide the distortion coefficient K1
  inline const double &distK1() const { return dist_k1_; };
  //! @brief Provide the distortion coefficient K2
  inline const double &distK2() const { return dist_k2_; };
  //! @brief Provide the distortion coefficient K3
  inline const double &distK3() const { return dist_k3_; };
  //! @brief Provide the distortion coefficient K4
  inline const double &distK4() const { return dist_k4_; };
  //! @brief Provide the distortion coefficient K5
  inline const double &distK5() const { return dist_k5_; };
  
  //! @brief Provide the (4 to 8 by 1) distortion coefficients matrix
  cv::Mat getDistorsionCoeff() const
  { 
    return (cv::Mat_<double>(8,1) <<   dist_k0_, dist_k1_, 
                                       dist_px_, dist_py_, 
                                       dist_k2_, dist_k3_, 
                                       dist_k4_, dist_k5_);
  };


  /**
   * @brief Computes the real pixel coordinates of a ideal point observed from 
   *        the normalized (canonical) camera.
   *        Typename _T represents the data type (e.g., float, double, ...)
   * 
   * @param scene_pt Input 3D ideal point
   * @param img_pt Output 2D image point: no checks are made to 
   *               verify whether the pixel is inside the image
   * 
   * No checks are made to verify whether the output pixel is inside the image
   */    
  template < typename _T > inline void denormalize( const _T src_pt[2], _T dest_pt[2] ) const;
  
  /**
   * @brief Computes the real pixel coordinates of a ideal point observed from 
   *        the normalized (canonical) camera. The distortion parameters are not used.
   *        Typename _T represents the data type (e.g., float, double, ...)
   * 
   * @param scene_pt Input 3D ideal point
   * @param img_pt Output 2D image point
   * 
   * No checks are made to verify whether the output pixel is inside the image
   * Use this function for efficiency reasons if the distortion parameters are zero or negligible.
   */
  template < typename _T > inline void denormalizeWithoutDistortion( const _T src_pt[2], 
                                                                     _T dest_pt[2] ) const;
  
                                                                     
//   template < typename _T > inline void normalizePoint( const _T src_pt[2], _T dest_pt[2] );
//   template < typename _T > inline void normalizePointWithoutDistortion( const _T src_pt[2], _T dest_pt[2] );

  
  /**
   * @brief Projects a single 3D scene point in the image plane, assuming
   *        the point in the camera reference frame.
   *        Typename _T represents the data type (e.g., double)
   * 
   * @param scene_pt Input 3D scene point
   * @param img_pt Output 2D image point
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * If the point is projected outside the image, or it is not possible to project 
   * the point or it is occluded, output coordinates and depth are set to -1.
   */    
  template< typename _T > inline void project( const _T scene_pt[3], 
                                               _T img_pt[2], _T &depth ) const;
  
                                               
  /**
   * @brief Projects a single 3D scene point in the image plane, assuming
   *        the point in the camera reference frame.
   *        Typename _T represents the data type (e.g., double)
   * 
   * @param scene_pt Input 3D scene point
   * @param img_pt Output 2D image point 
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * If the point is projected outside the image, or it is not possible to project 
   * the point or it is occluded, output coordinates and depth are set to -1.
   * Use this function for efficiency reasons if the distortion parameters are zero or negligible.
   */ 
  template< typename _T > inline void projectWithoutDistortion( const _T scene_pt[3], _T img_pt[2], 
                                                                _T &depth ) const;
  
  /**
   * @brief Projects a single 3D scene point in the image plane, using the 
   *        transformation provided in input. The rotation is expressed using the
   *        angle-axis notation.
   *        Typename _T represents the data type (e.g., double)
   * 
   * @param r_vec Rotation vector, in exponential notation (angle-axis)
   * @param t_vec Translation vector
   * @param scene_pt Input 3D scene point
   * @param img_pt Output 2D image point
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * If the point is projected outside the image, or it is not possible to project 
   * the point or it is occluded, output coordinates and depth are set to -1.
   */
  template < typename _T > inline void angAxProject( const _T r_vec[3], const _T t_vec[3], 
                                                     const _T scene_pt[3], _T img_pt[2], 
                                                     _T &depth ) const;
  
  /**
   * @brief Projects a single 3D scene point in the image plane, using the 
   *        transformation provided in input. The rotation is expressed using the
   *        angle-axis notation.
   *        Typename _T represents the data type (e.g., double)
   * 
   * @param r_vec Rotation vector, in exponential notation (angle-axis)
   * @param t_vec Translation vector
   * @param scene_pt Input 3D scene point
   * @param img_pt Output 2D image point
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * If the point is projected outside the image, or it is not possible to project 
   * the point or it is occluded, output coordinates and depth are set to -1.
   * Use this function for efficiency reasons if the distortion parameters are zero or negligible.
   */
  template < typename _T > inline void angAxProjectWithoutDistortion( const _T r_vec[3], const _T t_vec[3], 
                                                                      const _T scene_pt[3], _T img_pt[2], 
                                                                      _T &depth ) const;
  
  /**
   * 
   * @brief Projects a single 3D scene point in the image plane, using the 
   *        transformation provided in input. The rotation is expressed using a
   *        quaternion
   *        Typename _T represents the data type (e.g., double)
   * 
   * @param r_q Quaternion that represents the rotation. 
   * @param t_vec Translation vector
   * @param scene_pt Input 3D scene point
   * @param img_pt Output 2D image point
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * If the point is projected outside the image, or it is not possible to project 
   * the point or it is occluded, output coordinates and depth are set to -1.
   * It is not assumed that r_q has unit norm, but it is assumed that the norm is non-zero.
   */
  template < typename _T > inline void quatProject( const _T r_q[4], const _T t_vec[3], 
                                                    const _T scene_pt[3], _T img_pt[2], 
                                                    _T &depth ) const;

  /**
   * 
   * @brief Projects a single 3D scene point in the image plane, using the 
   *        transformation provided in input. The rotation is expressed using a
   *        quaternion
   *        Typename _T represents the data type (e.g., double)
   * 
   * @param r_q Quaternion that represents the rotation. 
   * @param t_vec Translation vector
   * @param scene_pt Input 3D scene point
   * @param img_pt Output 2D image point
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * If the point is projected outside the image, or it is not possible to project 
   * the point or it is occluded, output coordinates and depth are set to -1.
   * It is not assumed that r_q has unit norm, but it is assumed that the norm is non-zero.
   * Use this function for efficiency reasons if the distortion parameters are zero or negligible.
   */
  template < typename _T >  inline void quatProjectWithoutDistortion( const _T r_q[4], const _T t_vec[3], 
                                                                      const _T scene_pt[3], _T img_pt[2], 
                                                                      _T &depth ) const;
  
private:
  
  bool has_dist_coeff_;
  
  double fx_, fy_, cx_, cy_;
  double dist_px_, dist_py_, dist_k0_, dist_k1_, dist_k2_, dist_k3_, dist_k4_, dist_k5_;
     
  int img_width_, img_height_;
};


/* Implementation */

template < typename _T > 
  inline void PinholeCameraModel::denormalize( const _T src_pt[2], 
                                               _T dest_pt[2] ) const
{
  const _T &x = src_pt[0], &y = src_pt[1];
  
  _T x2 = x * x, y2 = y * y,
  xy_dist, r2, r4, r6, l_radial, h_radial, radial, tangential_x, tangential_y;
        
  r2 = x2 + y2;
  r6 = r2 * ( r4 = r2 * r2 );
  
  l_radial = _T(1.0) + _T(dist_k0_) * r2 + _T(dist_k1_) * r4 + _T(dist_k2_) * r6;
  h_radial = _T(1.0)/(_T(1.0) + _T(dist_k3_)*r2 + _T(dist_k4_)*r4 + _T(dist_k5_)*r6);
  radial = l_radial * h_radial;
  xy_dist = _T(2.0) * x * y;
  tangential_x = xy_dist * _T(dist_px_) + _T(dist_py_) * ( r2 + _T(2.0) * x2 );
  tangential_y = xy_dist * _T(dist_py_) + _T(dist_px_) * ( r2 + _T(2.0) * y2 );

  _T x_dist = x * radial + tangential_x; 
  _T y_dist = y * radial + tangential_y; 
  
  dest_pt[0] = x_dist * _T(fx_) + _T(cx_);
  dest_pt[1] = y_dist * _T(fy_) + _T(cy_);  
}

template < typename _T > 
  inline void PinholeCameraModel::denormalizeWithoutDistortion( const _T src_pt[2], 
                                                                _T dest_pt[2] ) const
{ 
  dest_pt[0] = src_pt[0] * _T(fx_) + _T(cx_);
  dest_pt[1] = src_pt[1] * _T(fy_) + _T(cy_);  
}

template< typename _T >  
  inline void PinholeCameraModel::project( const _T scene_pt[3], 
                                           _T img_pt[2], _T &depth ) const
{
  _T norm_img_pt[2] = {scene_pt[0], scene_pt[1]};
  const _T &z = scene_pt[2];
  
  if( z == _T(0) )
  {
    img_pt[0] =  _T(-1);
    img_pt[1] =  _T(-1);
    depth = _T(-1);
    return;
  }
  
  _T inv_z = _T(1.0)/z;
  norm_img_pt[0] *= inv_z; norm_img_pt[1] *= inv_z;
  
  denormalize( norm_img_pt, img_pt );

  if( img_pt[0] < _T(0) && img_pt[1] < _T(0) && 
      img_pt[0] >= _T(img_width_) && img_pt[1] >= _T(img_height_) )
  {
    img_pt[0] =  _T(-1);
    img_pt[1] =  _T(-1);
    depth = _T(-1);
  }
  else
    depth = z;
}

template< typename _T >  
  inline void PinholeCameraModel::projectWithoutDistortion( const _T scene_pt[3], _T img_pt[2], 
                                                            _T &depth ) const
{
  _T norm_img_pt[2] = {scene_pt[0], scene_pt[1]};
  const _T &z = scene_pt[2];
  
  if( z == _T(0) )
  {
    img_pt[0] =  _T(-1);
    img_pt[1] =  _T(-1);
    depth = _T(-1);
    return;
  }
  
  _T inv_z = _T(1.0)/z;
  norm_img_pt[0] *= inv_z; norm_img_pt[1] *= inv_z;
  
  denormalizeWithoutDistortion( norm_img_pt, img_pt );

  if( img_pt[0] < _T(0) && img_pt[1] < _T(0) && 
      img_pt[0] >= _T(img_width_) && img_pt[1] >= _T(img_height_) )
  {
    img_pt[0] =  _T(-1);
    img_pt[1] =  _T(-1);
    depth = _T(-1);
  }
  else
    depth = z;
}

template < typename _T > inline 
  void PinholeCameraModel::angAxProject( const _T r_vec[3], const _T t_vec[3], 
                                         const _T scene_pt[3], _T img_pt[2], 
                                         _T &depth ) const
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  // ceres::AngleAxisRotatePoint uses the rodriguez formula only away from zero
  ceres::AngleAxisRotatePoint(r_vec, scene_pt, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  project( transf_pt, img_pt, depth );
}

template < typename _T > inline 
  void PinholeCameraModel::angAxProjectWithoutDistortion( const _T r_vec[3], const _T t_vec[3], 
                                                          const _T scene_pt[3], _T img_pt[2], 
                                                          _T &depth ) const
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  // ceres::AngleAxisRotatePoint uses the rodriguez formula only away from zero
  ceres::AngleAxisRotatePoint(r_vec, scene_pt, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  projectWithoutDistortion( transf_pt, img_pt, depth );
}

template < typename _T > inline 
  void PinholeCameraModel::quatProject( const _T r_q[4], const _T t_vec[3], 
                                        const _T scene_pt[3], _T img_pt[2], 
                                        _T &depth ) const
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  ceres::QuaternionRotatePoint( r_q, scene_pt, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  project( transf_pt, img_pt, depth );
}

template < typename _T > inline 
  void PinholeCameraModel::quatProjectWithoutDistortion( const _T r_q[4], const _T t_vec[3], 
                                                         const _T scene_pt[3], _T img_pt[2], 
                                                         _T &depth ) const
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  ceres::QuaternionRotatePoint( r_q, scene_pt, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  projectWithoutDistortion( transf_pt, img_pt, depth );
}

};