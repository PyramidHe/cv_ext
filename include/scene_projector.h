#ifndef CV_EXT_SCENE_PROJECTOR_H
#define CV_EXT_SCENE_PROJECTOR_H

#include <omp.h>
#include <stdexcept>
#include <boost/concept_check.hpp>
#include <opencv2/opencv.hpp>

#include "conversions.h"

namespace cv_ext
{
/**
  * @brief Template utility class used for perspective projection (it can deals with occlusions). 
  *        The template types _TPoint3D and _TPoint2D represents the 3D scene points and 
  *        2D projected points types (i.e., XXX ). The should have x and y (and z for _TPoint3D) 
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
      
    camera_matrix_ = camera_matrix.clone();
    dist_coeff_ = dist_coeff.clone();
  };
  
  /**
   * @brief Provide a copy of the 3 by 3 camera matrix
   */
  cv::Mat getCameraMatrix(){ return camera_matrix_.clone(); };
  
  /**
   * @brief Provide a copy of the (4 to 8 by 1) distortion coefficients matrix
   */
  cv::Mat getDistorsionCoeff(){ return camera_matrix_.clone(); };
  
  /**
   * @brief Provide the size (width, height) of the image where points will be projected
   */  
  cv::Size getImageSize(){ return cv::Size(img_width_, img_height_); }
  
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
   * @brief Projects a vector of points given the camera intrinsic parameters
   * 
   * @param scene_pts Input 3D scene points
   * @param img_pts Output 3D image points: if a points is projected outside the image, 
   *                or if it is occluded, its coordinates are set to (-1, -1)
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
  cv::Mat camera_matrix_, dist_coeff_;
  int img_width_, img_height_;
  cv::Mat r_vec_, t_vec_;
  cv::Mat occ_mask_;
  bool parallelism_enabled_;
};

template < typename _TPoint3D, typename _TPoint2D > void SceneProjector<_TPoint3D, _TPoint2D > :: 
  projectPoints( const std::vector< _TPoint3D > &scene_pts, 
                  std::vector< _TPoint2D > &img_pts, 
                  bool check_occlusions )
{ 
  cv::Mat_<double>tmp_r_vec(r_vec_), r_mat, t(t_vec_);
  cv::Rodrigues(tmp_r_vec, r_mat );
    
  int pts_size = scene_pts.size();
  img_pts.resize(pts_size);
  double r_mat_00 = r_mat(0,0), r_mat_01 = r_mat(0,1), r_mat_02 = r_mat(0,2),
         r_mat_10 = r_mat(1,0), r_mat_11 = r_mat(1,1), r_mat_12 = r_mat(1,2),
         r_mat_20 = r_mat(2,0), r_mat_21 = r_mat(2,1), r_mat_22 = r_mat(2,2);
  double t_0 = t(0,0), t_1 = t(1,0), t_2 = t(2,0);
  
  cv::Mat_<double>cam_mat(camera_matrix_);
  double fx = cam_mat(0,0), fy = cam_mat(1,1),
         cx = cam_mat(0,2), cy = cam_mat(1,2);
  
  std::vector<double> scene_pts_z;
  scene_pts_z.resize(pts_size);
    
  if(!dist_coeff_.empty())
  {
    cv::Mat_<double>dist_coeff(dist_coeff_);

    double dist_k_0 = dist_coeff(0,0), dist_k_1 = dist_coeff(1,0), 
           dist_k_2 = 0.0f, dist_k_3 = 0.0f, dist_k_4 = 0.0f, dist_k_5 = 0.0f, 
           dist_px = dist_coeff(2,0), dist_py = dist_coeff(3,0);
    if( dist_coeff.rows > 4 )
      dist_k_2 = dist_coeff(4,0);
    if( dist_coeff.rows > 5 )
      dist_k_3 = dist_coeff(5,0);
    if( dist_coeff.rows > 6 )
      dist_k_4 = dist_coeff(6,0);
    if( dist_coeff.rows > 7 )
      dist_k_5 = dist_coeff(7,0);
    
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      const _TPoint3D &scene_pt = scene_pts[i];
      double x = r_mat_00*scene_pt.x + r_mat_01*scene_pt.y + r_mat_02*scene_pt.z + t_0,
             y = r_mat_10*scene_pt.x + r_mat_11*scene_pt.y + r_mat_12*scene_pt.z + t_1,
             z = r_mat_20*scene_pt.x + r_mat_21*scene_pt.y + r_mat_22*scene_pt.z + t_2;
            
      if( z == 0 )
      {
        img_pts[i] = _TPoint2D( -1, -1 );
        scene_pts_z[i] = -1 ;
        continue;
      }
      // Safer division
      double inv_z = 1.0/z;
      x *= inv_z; y *= inv_z;
      
      double x2_x = x * x, x2_y = y * y,
             xyd, r2, r4, r6, kr, h_kr, delta_x, delta_y, xd, yd;
            
      r2 = x2_x + x2_y;
      r6 = r2 * ( r4 = r2 * r2 );
      
      kr = 1.0 + dist_k_0 * r2 + dist_k_1 * r4 + dist_k_2 * r6;
      h_kr = 1.0/(1 + dist_k_3*r2 + dist_k_4*r4 + dist_k_5*r6);
      xyd = 2 * x * y;
      delta_x = xyd * dist_px + dist_py * ( r2 + 2 * x2_x );
      delta_y = xyd * dist_py + dist_px * ( r2 + 2 * x2_y );
  
      xd = x * kr * h_kr + delta_x, yd = y * kr * h_kr + delta_y;
      
      img_pts[i] = _TPoint2D(xd * fx + cx, yd * fy + cy);
      scene_pts_z[i] = z;
    }
  }
  else
  {
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      const _TPoint3D &scene_pt = scene_pts[i];
      double x = r_mat_00*scene_pt.x + r_mat_01*scene_pt.y + r_mat_02*scene_pt.z + t_0,
             y = r_mat_10*scene_pt.x + r_mat_11*scene_pt.y + r_mat_12*scene_pt.z + t_1,
             z = r_mat_20*scene_pt.x + r_mat_21*scene_pt.y + r_mat_22*scene_pt.z + t_2;
            
      if( z == 0 )
      {
        img_pts[i] = _TPoint2D( -1, -1 );
        scene_pts_z[i] = -1;
        continue;
      }
      // Safer division
      double inv_z = 1.0/z;
      x *= inv_z; y *= inv_z;
            
      img_pts[i] = _TPoint2D(x * fx + cx, y * fy + cy);
      scene_pts_z[i] = z;
    }
  }
  
  if( check_occlusions )
  {
    cv::Mat index_mask = cv::Mat_<int>(img_height_, img_width_, -1);
    occ_mask_ = cv::Mat_<uchar>(img_height_, img_width_, uchar(0));
    for( int i = 0; i < pts_size; i++)
    {
      int x = round(img_pts[i].x), y = round(img_pts[i].y);
      if(x >= 0 && y >= 0 && x < img_width_ - 1 && y <= img_height_ - 1)
      {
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
      else
        img_pts[i] = _TPoint2D( -1, -1 );
    }
  }
};

};
#endif // CV_EXT_SCENE_PROJECTOR_H
