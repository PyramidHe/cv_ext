#ifndef CV_EXT_SCENE_PROJECTOR_H
#define CV_EXT_SCENE_PROJECTOR_H

#include <omp.h>
#include <stdexcept>
#include <boost/concept_check.hpp>
#include <opencv2/opencv.hpp>
#include <limits>
#include "ceres/rotation.h"

#include "conversions.h"

namespace cv_ext
{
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
   * @brief Constructor: just checks and stores inputs
   * 
   * @param camera_matrix Linear intrinsic parameters of the camera: it is a 3 by 3 matrix
   * @param img_width Width of the image where points will be projected
   * @param img_height Height of the image where points will be projected
   * @param dist_coeff Distortion coefficients, i.e. non-linear intrinsic parameters 
   *                   of the camera: it could be a 4 to 8 by 1 matrix
   * 
   */
  SceneProjector( const cv::Mat &camera_matrix, int img_width, int img_height,
                  const cv::Mat &dist_coeff = cv::Mat() ) :
    img_width_(img_width), img_height_(img_height),
    r_vec_(cv::Mat_<double>(3,1, 0.0)),
    t_vec_(cv::Mat_<double>(3,1, 0.0)),
    has_dist_coeff_(false),
    parallelism_enabled_(false)
  {
    if( camera_matrix.channels() != 1 || 
        camera_matrix.rows != 3 || camera_matrix.cols != 3 || 
        ( !dist_coeff.empty() && (dist_coeff.channels() != 1 ||
          dist_coeff.rows < 4 || dist_coeff.cols != 1 )))
      throw std::invalid_argument("SceneProjector::camera_matrix or dist_coeff wrong size");
    
    if( img_width <= 0 || img_height <= 0 )
      throw std::invalid_argument("SceneProjector::enableOcclusionDetection() : \
                                   img_width and img_height must be > 0");
    
    cv::Mat_<double>tmp_cam_mat(camera_matrix);
    
    fx_ = tmp_cam_mat(0,0); 
    fy_ = tmp_cam_mat(1,1);
    cx_ = tmp_cam_mat(0,2); 
    cy_ = tmp_cam_mat(1,2);
    
    has_dist_coeff_ = !dist_coeff.empty();
    dist_k_0_ = dist_k_1_ = dist_k_2_ = dist_k_3_ = dist_k_4_ = dist_k_5_ = dist_px_ = dist_py_ = 0;
    
    if( has_dist_coeff_ )
    {
      cv::Mat_<double>tmp_dist_coeff(dist_coeff);

      dist_k_0_ = tmp_dist_coeff(0,0);
      dist_k_1_ = tmp_dist_coeff(1,0); 
      dist_px_ = tmp_dist_coeff(2,0);
      dist_py_ = tmp_dist_coeff(3,0);
      
      if( tmp_dist_coeff.rows > 4 )
        dist_k_2_ = tmp_dist_coeff(4,0);
      if( tmp_dist_coeff.rows > 5 )
        dist_k_3_ = tmp_dist_coeff(5,0);
      if( tmp_dist_coeff.rows > 6 )
        dist_k_4_ = tmp_dist_coeff(6,0);
      if( tmp_dist_coeff.rows > 7 )
        dist_k_5_ = tmp_dist_coeff(7,0);      
    }
  };
  
  /**
   * @brief Provide the 3 by 3 camera matrix
   */
  cv::Mat getCameraMatrix() const { return (cv::Mat_<double>(3,3) << fx_, 0, cx_, 0, fy_, cy_, 0, 0, 1); };
  
  /**
   * @brief Provide the (4 to 8 by 1) distortion coefficients matrix
   */
  cv::Mat getDistorsionCoeff() const
  { 
    return (cv::Mat_<double>(8,1) <<   dist_k_0_, dist_k_1_, dist_px_, dist_py_, 
                                       dist_k_2_, dist_k_3_, dist_k_4_, dist_k_5_);
  };
  
  /**
   * @brief Provide the size (width, height) of the image where points will be projected
   */  
  cv::Size getImageSize() const { return cv::Size(img_width_, img_height_); };
  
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
   * @brief Set current rigid body transformation
   * 
   * @param r_vec 3 by 1 rotation vector, in exponential notation (angle-axes)
   * @param t_vec 3 by 1 translation vector, in exponential notation (angle-axes)
   * 
   */
  void setTransformation(const cv::Mat &r_vec, const cv::Mat &t_vec)
  {
    if( r_vec.channels() != 1 || r_vec.rows != 3 || r_vec.cols != 1 || 
        t_vec.channels() != 1 || t_vec.rows != 3 || t_vec.cols != 1 )
      throw std::invalid_argument("SceneProjector::setTransformation() : \
                                   r_vec and t_vec musthave size 3 X 1");
    
    r_vec_ = cv::Mat_<double>(r_vec);
    t_vec_ = cv::Mat_<double>(t_vec);
  };

  /**
   * @brief Set current rigid body transformation
   * 
   * @param g_vec Rigid body transformation in SE(3)
   * 
   */
  void setTransformation( const Eigen::Matrix4d &g_mat )
  {
    transfMat2Exp<double>( g_mat, r_vec_, t_vec_ );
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
   * @brief Projects a single point given the camera intrinsic parameters and a
   *        transformation provided in input
   * 
   * @param r_vec rotation vector, in exponential notation (angle-axes)
   * @param t_vec translation vector, in exponential notation (angle-axes)
   * @param point3D Input 3D scene point
   * @param point2D Output 2D image point: if the point is projected outside the image,
   *                or it is not possible to project the point or it is occluded, 
   *                coordinates are set to (-1, -1)
   * @param depth Output z coordinate of the point in the camera reference frame
   * 
   * Utility function to be used for instance with the Ceres library to compute a cost function.
   * projectPoint() does not modify the internal transformation provided with setTransformation()
   */  
  inline void projectPoint( const double r_vec[3], 
                            const double t_vec[3], 
                            const double point3D[3], 
                            double point2D[2], double &depth ) const;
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
  
  inline void projectPointWithDistortion( const double r_vec[3], 
                                          const double t_vec[3], 
                                          const double point3D[3], 
                                          double point2D[2], double &depth ) const;
                                            
  inline void projectPointWithoutDistortion( const double r_vec[3], 
                                             const double t_vec[3], 
                                             const double point3D[3], 
                                             double point2D[3], double &depth ) const;                                          
  
  double fx_, fy_, cx_, cy_;
  double dist_k_0_, dist_k_1_, dist_k_2_, dist_k_3_, 
         dist_k_4_, dist_k_5_, dist_px_, dist_py_;
  int img_width_, img_height_;
  cv::Mat r_vec_, t_vec_;
  cv::Mat occ_mask_;
  bool has_dist_coeff_;
  bool parallelism_enabled_;
};


/* Implementation */

template < typename _TPoint3D, typename _TPoint2D > void SceneProjector<_TPoint3D, _TPoint2D > :: 
  projectPoints( const std::vector< _TPoint3D > &scene_pts, 
                  std::vector< _TPoint2D > &img_pts, 
                  bool check_occlusions )
{ 
  const double r_vec[3] = { r_vec_.at<double>(0), r_vec_.at<double>(1), r_vec_.at<double>(2) },
               t_vec[3] = { t_vec_.at<double>(0), t_vec_.at<double>(1), t_vec_.at<double>(2) };
  
  int pts_size = scene_pts.size();
  img_pts.resize(pts_size);
  
  std::vector<double> scene_pts_z;
  scene_pts_z.resize(pts_size);
    
  if( has_dist_coeff_ )
  {    
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      const double scene_pt[3] = { scene_pts[i].x, scene_pts[i].y, scene_pts[i].z };
      double proj_pt[2], depth;
      projectPointWithDistortion( r_vec, t_vec, scene_pt, proj_pt, depth );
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
      projectPointWithoutDistortion( r_vec, t_vec, scene_pt, proj_pt, depth );
      img_pts[i] = _TPoint2D( proj_pt[0], proj_pt[1]);
      scene_pts_z[i] = depth;
    }
  }
  
  if( check_occlusions )
  {
    cv::Mat index_mask = cv::Mat_<int>(img_height_, img_width_, -1);
    occ_mask_ = cv::Mat_<uchar>(img_height_, img_width_, uchar(0));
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

template < typename _TPoint3D, typename _TPoint2D > void SceneProjector<_TPoint3D, _TPoint2D > ::
  projectPoint( const double r_vec[3], const double t_vec[3], 
                const double point3D[3], double point2D[2], double &depth ) const
{
  if( has_dist_coeff_ )
    projectPointWithDistortion( r_vec, t_vec, point3D, point2D[2], depth );
  else
    projectPointWithoutDistortion( r_vec, t_vec, point3D, point2D[2], depth );
}
                            
template < typename _TPoint3D, typename _TPoint2D > void SceneProjector<_TPoint3D, _TPoint2D > ::
  projectPointWithDistortion( const double r_vec[3], const double t_vec[3], 
                              const double point3D[3], double point2D[2], double &depth ) const
{
  double transf_pt[3];
  double &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  // ceres::AngleAxisRotatePoint uses the rodriguez formula only away from zero
  ceres::AngleAxisRotatePoint(r_vec, point3D, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  if( z == 0 )
  {
    point2D[0] =  -1;
    point2D[1] =  -1;
    depth = -1 ;
    return;
  }
  // Safer division
  double inv_z = 1.0/z;
  x *= inv_z; y *= inv_z;
  
  double x2_x = x * x, x2_y = y * y,
          xyd, r2, r4, r6, kr, h_kr, delta_x, delta_y, xd, yd;
        
  r2 = x2_x + x2_y;
  r6 = r2 * ( r4 = r2 * r2 );
  
  kr = 1.0 + dist_k_0_ * r2 + dist_k_1_ * r4 + dist_k_2_ * r6;
  h_kr = 1.0/(1 + dist_k_3_*r2 + dist_k_4_*r4 + dist_k_5_*r6);
  xyd = 2 * x * y;
  delta_x = xyd * dist_px_ + dist_py_ * ( r2 + 2 * x2_x );
  delta_y = xyd * dist_py_ + dist_px_ * ( r2 + 2 * x2_y );

  xd = x * kr * h_kr + delta_x, yd = y * kr * h_kr + delta_y;
  
  double u = xd * fx_ + cx_, v = yd * fy_ + cy_;
  int r_u = round(u), r_v = round(v);
  if( r_u < 0 || r_v < 0 || r_u > img_width_ - 1 || r_v > img_height_ - 1 )
  {
    point2D[0] =  -1;
    point2D[1] =  -1;
    depth = -1;
  }
  else
  {   
    point2D[0] =  u;
    point2D[1] =  v;
    depth = z;
  }
}

template < typename _TPoint3D, typename _TPoint2D > void SceneProjector<_TPoint3D, _TPoint2D > ::
  projectPointWithoutDistortion( const double r_vec[3], const double t_vec[3], 
                                 const double point3D[3], double point2D[2], double &depth ) const
{
  double transf_pt[3];
  double &x = transf_pt[0], &y = transf_pt[1], &z = transf_pt[2];
  // ceres::AngleAxisRotatePoint uses the rodriguez formula only away from zero
  ceres::AngleAxisRotatePoint(r_vec, point3D, transf_pt);
  x += t_vec[0];
  y += t_vec[1];
  z += t_vec[2];
  
  if( z == 0 )
  {
    point2D[0] =  -1;
    point2D[1] =  -1;
    depth = -1;
    return;
  }
  
  // Safer division
  double inv_z = 1.0/z;
  x *= inv_z; y *= inv_z;
  
  double u = x * fx_ + cx_, v = y * fy_ + cy_;
  int r_u = round(u), r_v = round(v);
  if( r_u < 0 || r_v < 0 || r_u > img_width_ - 1 || r_v > img_height_ - 1 )
  {
    point2D[0] =  -1;
    point2D[1] =  -1;
    depth = -1;
  }
  else
  {   
    point2D[0] =  u;
    point2D[1] =  v;
    depth = z;
  }
}

};
#endif // CV_EXT_SCENE_PROJECTOR_H
