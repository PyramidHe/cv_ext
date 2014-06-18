#ifndef CV_EXT_SCENE_PROJECTOR_H
#define CV_EXT_SCENE_PROJECTOR_H

#include <omp.h>
#include <stdexcept>
#include <boost/concept_check.hpp>
#include <opencv2/opencv.hpp>
#include <limits>
#include "ceres/rotation.h"

#include "conversions.h"

/* TODO
 * 
 * In scene projector, use quaternions
 */
namespace cv_ext
{
/**
  * @brief Template container class used to store the camera intrinsic parameters.
  *        _T represents the parameters type (e.g., float, double, ...)
  */
class CameraIntrinsicParameters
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
  CameraIntrinsicParameters( const cv::Mat &camera_matrix, int img_width, int img_height,
                             double size_scale_factor = 1.0, const cv::Mat &dist_coeff = cv::Mat() ) :
    img_width_(img_width/size_scale_factor), img_height_(img_height/size_scale_factor)
  {
    if( img_width <= 0 || img_height <= 0 )
      throw std::invalid_argument("CameraIntrinsicParameters::img_width and img_height must be > 0");
      
    if( camera_matrix.channels() != 1 || 
        camera_matrix.rows != 3 || camera_matrix.cols != 3 || 
        ( !dist_coeff.empty() && (dist_coeff.channels() != 1 ||
          dist_coeff.rows < 4 || dist_coeff.cols != 1 )))
      throw std::invalid_argument("CameraIntrinsicParameters::camera_matrix or dist_coeff wrong size");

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
  
private:
  
  bool has_dist_coeff_;
  
  double fx_, fy_, cx_, cy_;
  double dist_px_, dist_py_, dist_k0_, dist_k1_, dist_k2_, dist_k3_, dist_k4_, dist_k5_;
     
  int img_width_, img_height_;
};


/**
  * @brief Projects a single point given the camera intrinsic parameters assuming
  *        the point in the camera reference frame
  *        Typename _T represents the data type (e.g., double)
  * 
  * @param i_params The camera intrinsic parameters object 
  * @param point3D Input 3D scene point
  * @param point2D Output 2D image point: if the point is projected outside the image,
  *                or it is not possible to project the point or it is occluded, 
  *                coordinates are set to (-1, -1)
  * @param depth Output z coordinate of the point in the camera reference frame
  */    
template < typename _T > inline void projectPointWithDistortion( const CameraIntrinsicParameters &i_params, 
                                                                 const _T point3D[3], _T point2D[2], 
                                                                 _T &depth );


/**
  * @brief Projects a single point given the camera intrinsic parameters assuming
  *        the point in the camera reference frame. The distortion parameters are not used. 
  *        Typename _T represents the data type (e.g., double)
  *
  * @param i_params The camera intrinsic parameters object 
  * @param point3D Input 3D scene point
  * @param point2D Output 2D image point: if the point is projected outside the image,
  *                or it is not possible to project the point or it is occluded, 
  *                coordinates are set to (-1, -1)
  * @param depth Output z coordinate of the point in the camera reference frame
  */  
template < typename _T > inline void projectPointWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                                                    const _T point3D[3], _T point2D[2], 
                                                                    _T &depth );

/** @brief Rotation type used for PointProjector object partial specialization */
enum RotationType
{
  ANGLE_AXIS = 3,
  QUATERNIONS = 4
};

/** @brief Basic template struct used for partial specialization.
 *         Typename _T represents the data type (e.g., double), _RTYPE the rotation type.
 */
template< typename _T, enum RotationType _RTYPE > struct PointProjector
{
  static inline  void projectPointWithDistortion( const CameraIntrinsicParameters &i_params, 
                                                  const _T rot[_RTYPE], const _T t_vec[3], 
                                                  const _T point3D[3], _T point2D[2], 
                                                  _T &depth );
  
  static inline  void projectPointWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                                     const _T rot[_RTYPE], const _T t_vec[3], 
                                                     const _T point3D[3], _T point2D[2], 
                                                     _T &depth );
};


/** @brief Partial specialization of the PointProjector basic struct for transformations that represent
 *         rotations with the angle-axis notation. Typename _T represents the data type.
 * 
 *  Example of usage of the functions:
 *  
 *  PointProjector<double, ANGLE_AXIS>::project( i_params, r_vec, t_vec, scene_pt, proj_pt, depth );
 */
template< typename _T> struct PointProjector< _T, ANGLE_AXIS >
{
  /**
    * @brief Projects a single point given the camera intrinsic parameters and a
    *        transformation provided in input. 
    * 
    * @param i_params The camera intrinsic parameters object 
    * @param r_vec Rotation vector, in exponential notation (angle-axis)
    * @param t_vec Translation vector
    * @param point3D Input 3D scene point
    * @param point2D Output 2D image point: if the point is projected outside the image,
    *                or it is not possible to project the point or it is occluded, 
    *                coordinates are set to (-1, -1)
    * @param depth Output z coordinate of the point in the camera reference frame
    */    
  static inline void project( const CameraIntrinsicParameters &i_params, 
                                            const _T r_vec[3], const _T t_vec[3], 
                                            const _T point3D[3], _T point2D[2], 
                                            _T &depth );

  /**
    * @brief Projects a single point given the camera intrinsic parameters and a
    *        transformation provided in input. The distortion parameters are not used. 
    *        Typename _T represents the data type (e.g., double)
    *
    * @param i_params The camera intrinsic parameters object 
    * @param r_vec Rotation vector, in exponential notation (angle-axis)
    * @param t_vec Translation vector
    * @param point3D Input 3D scene point
    * @param point2D Output 2D image point: if the point is projected outside the image,
    *                or it is not possible to project the point or it is occluded, 
    *                coordinates are set to (-1, -1)
    * @param depth Output z coordinate of the point in the camera reference frame
    */  
  static inline void projectWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                               const _T r_vec[3], const _T t_vec[3], 
                                               const _T point3D[3], _T point2D[2], 
                                               _T &depth );

};

/** @brief Partial specialization of the PointProjector basic struct for transformations that represent
 *         rotations with quaternions. Typename _T represents the data type.
 * 
 *  Example of usage of the functions:
 *  
 *  PointProjector<double, QUATERNIONS>::project( i_params, quaternion, t_vec, scene_pt, proj_pt, depth );
 */
template< typename _T> struct PointProjector< _T, QUATERNIONS >
{
  /**
    * @brief Projects a single point given the camera intrinsic parameters and a
    *        transformation provided in input. 
    *        Typename _T represents the data type (e.g., double)
    * 
    * @param i_params The camera intrinsic parameters object 
    * @param r_q Quaternion that represents the rotation. It is not assumed that r_q has unit norm, but
    *            it is assumed that the norm is non-zero.
    * @param t_vec Translation vector
    * @param point3D Input 3D scene point
    * @param point2D Output 2D image point: if the point is projected outside the image,
    *                or it is not possible to project the point or it is occluded, 
    *                coordinates are set to (-1, -1)
    * @param depth Output z coordinate of the point in the camera reference frame
    */    
  static inline void project( const CameraIntrinsicParameters &i_params, 
                              const _T r_q[4], const _T t_vec[3], 
                              const _T point3D[3], _T point2D[2], 
                              _T &depth );

  /**
    * @brief Projects a single point given the camera intrinsic parameters and a
    *        transformation provided in input. The distortion parameters are not used. 
    *        Typename _T represents the data type (e.g., double)
    *
    * @param i_params The camera intrinsic parameters object 
    * @param r_q Quaternion that represents the rotation. It is not assumed that r_q has unit norm, but
    *            it is assumed that the norm is non-zero.
    * @param t_vec translation vector
    * @param point3D Input 3D scene point
    * @param point2D Output 2D image point: if the point is projected outside the image,
    *                or it is not possible to project the point or it is occluded, 
    *                coordinates are set to (-1, -1)
    * @param depth Output z coordinate of the point in the camera reference frame
    */  
  static inline void projectWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                               const _T r_q[4], const _T t_vec[3], 
                                               const _T point3D[3], _T point2D[2], 
                                               _T &depth );
};

/**
  * @brief Template utility class used for perspective projection (it can deals with occlusions). 
  *        The template types _TPoint3D and _TPoint2D represents the 3D scene points and 
  *        2D projected points types (e.g., cv::Point3d ). The should have x and y (and z for _TPoint3D) 
  *        fields, and basic constructor like _TPoint3D(T _x, T _y, T _z)
  */
template < typename _TPoint3D, typename _TPoint2D > class SceneProjector
{
public:
  
  /**
   * @brief Constructor: just stores the parameters
   * 
   * @param params The camera intrinsic parameters object
   */
  SceneProjector( CameraIntrinsicParameters &params ) :
    i_params_(params),
    parallelism_enabled_(false) 
    {
      r_quat_[0] = 1.0; r_quat_[1] = r_quat_[2] = r_quat_[3] = 1.0;
      t_vec_[0] = t_vec_[1] = t_vec_[2];
    };

  /**
   * @brief Provide the camera intrinsic parameters object used for projection
   */
  CameraIntrinsicParameters intrinsicParams(){ return i_params_; };
  
  /**
   * @brief Enable/disable parallelism for the projected algorithm
   * 
   * @param enable If true, projection algorithm is run in a parallel region,
   *               otherwise it is run as a single thread
   */
  void enableParallelism( bool enable ){ parallelism_enabled_ = enable; };
  
  /**
   * @brief Return true is the projection algorithm is run in a parallel region
   */
  bool isParallelismEnabled(){ return parallelism_enabled_; };

  /**
   * @brief Set current rigid body transformation (quaternion rotation + translation)
   * 
   * @param r_quat Quaternion that represents the rotation. It is not assumed that r_quat has unit norm, but
    *              it is assumed that the norm is non-zero.
   * @param t_vec Translation vector
   * 
   */
  void setTransformation(const double r_quat[4], const double t_vec[3] )
  {
    r_quat_[0] = r_quat[0]; r_quat_[1] = r_quat[1]; r_quat_[2] = r_quat[2]; r_quat_[3] = r_quat[3];
    t_vec_[0] = t_vec[0]; t_vec_[1] = t_vec[1]; t_vec_[2] = t_vec[2];
  };
  
  /**
   * @brief Set current rigid body transformation (angle-axis or quaternion rotation + translation)
   * 
   * @param r_vec 3 by 1 rotation vector, in exponential notation (angle-axis),
   *              or 4 x 1 quaternion that represents the rotation. 
   *              It is not assumed that r_quat has unit norm, but
    *             it is assumed that the norm is non-zero.
   * @param t_vec 3 by 1 translation vector
   * 
   */
  void setTransformation(const cv::Mat &r_vec, const cv::Mat &t_vec)
  {
    if( r_vec.channels() != 1 || ( r_vec.rows != 3 && r_vec.rows != 4 )|| r_vec.cols != 1 || 
        t_vec.channels() != 1 || t_vec.rows != 3 || t_vec.cols != 1 )
      throw std::invalid_argument("SceneProjector::setTransformation() : \
                                   r_vec must have size 3 X 1 or 4 x 1, t_vec must have size 3 X 1");

    if( t_vec.rows == 3 )
    {
      cv::Mat_<double> angle_axis = cv::Mat_<double>(r_vec);
      ceres::AngleAxisToQuaternion((const double*)angle_axis.data, r_quat_);
      cv::Mat translation(3, 1, cv::DataType<double>::type, t_vec_);
      t_vec.convertTo(translation, translation.type());
    }
    else if ( t_vec.rows == 4 )
    {
      cv::Mat rotation_quat(4, 1, cv::DataType<double>::type, r_quat_);
      r_vec.convertTo(rotation_quat, rotation_quat.type());
      cv::Mat translation(3, 1, cv::DataType<double>::type, t_vec_);
      t_vec.convertTo(translation, translation.type());
    }
  };

 
  /**
   * @brief Projects a vector of points given the camera intrinsic parameters and the 
   *        transformation previously provided with setTransformation()
   * 
   * @param scene_pts Input 3D scene points
   * @param img_pts Output 2D image points: if a point is projected outside the image,
   *                or it is not possible to project the point or it is occluded, 
   *                coordinates are set to (-1, -1)
   * @param check_occlusions If this flag is set, an (approximate) check on 
   *                         occlusions is performed.
   */
  void projectPoints( const std::vector< _TPoint3D > &scene_pts, 
                      std::vector< _TPoint2D > &img_pts, 
                      bool check_occlusions = false );

  /**
   * @brief Provide a reference to the occlusion mask.
   *        After calling projectPoints() with check_occlusions = true, 
   *        it is possible to query the positions (i.e., an image mask)
   *        of the occluded points.
   * 
   * @return The (binary) image mask with highlighted the current positions of 
   *         the occlusions
   */  
  const cv::Mat & getOcclusionsMask() { return occ_mask_; };

private:
  
  CameraIntrinsicParameters i_params_;
  double r_quat_[4]; 
  double t_vec_[3];
  cv::Mat occ_mask_;
  bool parallelism_enabled_;
};


/* Implementation */

template < typename _TPoint3D, typename _TPoint2D > void SceneProjector<_TPoint3D, _TPoint2D > :: 
  projectPoints( const std::vector< _TPoint3D > &scene_pts, 
                  std::vector< _TPoint2D > &img_pts, 
                  bool check_occlusions )
{   
  int pts_size = scene_pts.size();
  img_pts.resize(pts_size);
  
  std::vector<double> scene_pts_z;
  scene_pts_z.resize(pts_size);
    
  if( i_params_.hasDistCoeff() )
  {    
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      const double scene_pt[3] = { scene_pts[i].x, scene_pts[i].y, scene_pts[i].z };
      double proj_pt[2], depth;
      PointProjector< double, QUATERNIONS >::project( i_params_, r_quat_, t_vec_, 
                                                    scene_pt, proj_pt, depth );
      img_pts[i] = _TPoint2D( proj_pt[0], proj_pt[1]);
      scene_pts_z[i] = depth;
    }
  }
  else
  {
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      const double scene_pt[3] = { scene_pts[i].x, scene_pts[i].y, scene_pts[i].z };
      double proj_pt[2], depth;
      PointProjector< double, QUATERNIONS >::projectWithoutDistortion( i_params_, r_quat_, t_vec_,
                                                                       scene_pt, proj_pt, depth );
      img_pts[i] = _TPoint2D( proj_pt[0], proj_pt[1]);
      scene_pts_z[i] = depth;
    }
  }
  
  if( check_occlusions )
  {
    cv::Mat index_mask = cv::Mat_<int>(i_params_.imgHeight(), i_params_.imgWidth(), -1);
    occ_mask_ = cv::Mat_<uchar>(i_params_.imgHeight(), i_params_.imgWidth(), uchar(0));
    for( int i = 0; i < pts_size; i++)
    {
      if( img_pts[i].x >= 0 )
      {
        int x = round(img_pts[i].x), y = round(img_pts[i].y);
        int selected_idx = index_mask.at<int>(y,x);
        if( selected_idx < 0 )
          index_mask.at<int>(y,x) = i;
        else
        {
          // Occlusion
          if( scene_pts_z[i] < scene_pts_z[selected_idx] )
          {
            img_pts[selected_idx] = _TPoint2D( -1, -1 );
            index_mask.at<int>(y,x) = i;
          }
          else
            img_pts[i] = _TPoint2D( -1, -1 );       
          occ_mask_.at<uchar>(y,x) = 255;
        }
      }
    }
  }
};

                            
template < typename _T > inline void projectPointWithDistortion( const CameraIntrinsicParameters &i_params, 
                                                                 const _T point3D[3], _T point2D[2], 
                                                                 _T &depth )
{
  _T x = point3D[0], y = point3D[1], z = point3D[2];
  
  if( z == _T(0) )
  {
    point2D[0] =  _T(-1);
    point2D[1] =  _T(-1);
    depth = _T(-1);
    return;
  }
  // Safer division
  _T inv_z = _T(1.0)/z;
  x *= inv_z; y *= inv_z;
  
  _T x2_x = x * x, x2_y = y * y,
     xyd, r2, r4, r6, kr, h_kr, delta_x, delta_y, xd, yd;
        
  r2 = x2_x + x2_y;
  r6 = r2 * ( r4 = r2 * r2 );
  
  kr = _T(1.0) + _T(i_params.distK0()) * r2 + _T(i_params.distK1()) * r4 + _T(i_params.distK2()) * r6;
  h_kr = _T(1.0)/(_T(1.0) + _T(i_params.distK3())*r2 + _T(i_params.distK4())*r4 + _T(i_params.distK5())*r6);
  xyd = _T(2.0) * x * y;
  delta_x = xyd * _T(i_params.distPx()) + _T(i_params.distPy()) * ( r2 + _T(2.0) * x2_x );
  delta_y = xyd * _T(i_params.distPy()) + _T(i_params.distPx()) * ( r2 + _T(2.0) * x2_y );

  xd = x * kr * h_kr + delta_x, yd = y * kr * h_kr + delta_y;
  
  _T u = xd * _T(i_params.fx()) + _T(i_params.cx()), v = yd * _T(i_params.fy()) + _T(i_params.cy());
  
  if(u < _T(0) && v < _T(0) && u >= _T(i_params.imgWidth()) && v >= _T(i_params.imgHeight()) )
  {
    point2D[0] =  _T(-1);
    point2D[1] =  _T(-1);
    depth = _T(-1);
  }
  else
  {   
    point2D[0] =  u;
    point2D[1] =  v;
    depth = z;
  }
}

template < typename _T > inline void projectPointWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                                                    const _T point3D[3], _T point2D[2], 
                                                                    _T &depth )
{
  _T x = point3D[0], y = point3D[1], z = point3D[2];
  
  if( z == _T(0) )
  {
    point2D[0] =  _T(-1);
    point2D[1] =  _T(-1);
    depth = _T(-1);
    return;
  }
  
  // Safer division
  _T inv_z = _T(1.0)/z;
  x *= inv_z; y *= inv_z;
  
  _T u = x * _T(i_params.fx()) + _T(i_params.cx()), v = y * _T(i_params.fy()) + _T(i_params.cy());
  if( u < _T(0) && v < _T(0) && u >= _T(i_params.imgWidth()) && v >= _T(i_params.imgHeight()) )
  {
    point2D[0] =  _T(-1);
    point2D[1] =  _T(-1);
    depth = _T(-1);
  }
  else
  {   
    point2D[0] =  _T(u);
    point2D[1] =  _T(v);
    depth = _T(z);
  }
}


template < typename _T > inline 
  void PointProjector< _T, ANGLE_AXIS >::project( const CameraIntrinsicParameters &i_params, 
                                                  const _T r_vec[3], const _T t_vec[3], 
                                                  const _T point3D[3], _T point2D[2], 
                                                  _T &depth )
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  // ceres::AngleAxisRotatePoint uses the rodriguez formula only away from zero
  ceres::AngleAxisRotatePoint(r_vec, point3D, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  projectPointWithDistortion<_T>( i_params, transf_pt, point2D, depth );
}

template < typename _T > inline 
  void PointProjector< _T, ANGLE_AXIS >::projectWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                                                   const _T r_vec[3], const _T t_vec[3], 
                                                                   const _T point3D[3], _T point2D[2], 
                                                                   _T &depth )
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  // ceres::AngleAxisRotatePoint uses the rodriguez formula only away from zero
  ceres::AngleAxisRotatePoint(r_vec, point3D, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  projectPointWithoutDistortion<_T>( i_params, transf_pt, point2D, depth );
}

template < typename _T > inline 
  void PointProjector< _T, QUATERNIONS >::project( const CameraIntrinsicParameters &i_params, 
                                                   const _T r_q[4], const _T t_vec[3], 
                                                   const _T point3D[3], _T point2D[2], 
                                                   _T &depth )
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  ceres::QuaternionRotatePoint( r_q, point3D, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  projectPointWithDistortion<_T>( i_params, transf_pt, point2D, depth );
}

template < typename _T > inline 
  void PointProjector< _T, QUATERNIONS >::projectWithoutDistortion( const CameraIntrinsicParameters &i_params, 
                                                                    const _T r_q[4], const _T t_vec[3], 
                                                                    const _T point3D[3], _T point2D[2], 
                                                                    _T &depth )
{
  _T transf_pt[3];
  _T &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  ceres::QuaternionRotatePoint( r_q, point3D, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  projectPointWithoutDistortion<_T>( i_params, transf_pt, point2D, depth );
}

};
#endif // CV_EXT_SCENE_PROJECTOR_H
