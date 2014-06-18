#pragma once

#include <omp.h>
#include <stdexcept>
#include <boost/concept_check.hpp>

#include "pinhole_camera_model.h"

namespace cv_ext
{

/**
 * @brief Template utility class used for perspective projection (using the pinhole model)
 *        It can deals with occlusions. 
 *        The template types _TPoint3D and _TPoint2D represents the 3D scene points and 
 *        2D projected points types (e.g., cv::Point3d ). They should have x and y (and 
 *        also z for _TPoint3D) fields, and basic constructors like _TPoint3D(T _x, T _y, T _z)
 */
template < typename _TPoint3D, typename _TPoint2D > class PinholeSceneProjector
{
public:
  
  /**
   * @brief Constructor: just stores the parameters
   * 
   * @param cam_model The camera model object
   */
  PinholeSceneProjector( PinholeCameraModel &cam_model ) :
    cam_model_(cam_model),
    parallelism_enabled_(false) 
  {
    r_quat_[0] = 1.0; r_quat_[1] = r_quat_[2] = r_quat_[3] = 1.0;
    t_vec_[0] = t_vec_[1] = t_vec_[2];
  };

  /**
   * @brief Provide the camera model object used for projection
   */
  PinholeCameraModel cameraModel(){ return cam_model_; };
  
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
   */
  void setTransformation(const double r_quat[4], const double t_vec[3] )
  {
    r_quat_[0] = r_quat[0]; r_quat_[1] = r_quat[1]; r_quat_[2] = r_quat[2]; r_quat_[3] = r_quat[3];
    t_vec_[0] = t_vec[0]; t_vec_[1] = t_vec[1]; t_vec_[2] = t_vec[2];
  };
  
  /**
   * @brief Set current rigid body transformation (angle-axis rotation + translation)
   * 
   * @param r_vec 3 by 1 rotation vector, in exponential notation (angle-axis)
   * @param t_vec 3 by 1 translation vector
   */
  void setTransformation(const cv::Mat &r_vec, const cv::Mat &t_vec)
  {
    if( r_vec.channels() != 1 || r_vec.rows != 3 || r_vec.cols != 1 || 
        t_vec.channels() != 1 || t_vec.rows != 3 || t_vec.cols != 1 )
      throw std::invalid_argument("SceneProjector::setTransformation() : \
                                   r_vec and t_vec musthave size 3 X 1");

    cv::Mat_<double> angle_axis = cv::Mat_<double>(r_vec);
    ceres::AngleAxisToQuaternion((const double*)angle_axis.data, r_quat_);
    cv::Mat translation(3, 1, cv::DataType<double>::type, t_vec_);
    t_vec.convertTo(translation, translation.type());
  };

 
  /**
   * @brief Projects a vector of points given the 
   *        transformation previously provided with setTransformation()
   * 
   * @param scene_pts Input 3D scene points
   * @param img_pts Output 2D image points
   * @param check_occlusions If this flag is set, an (approximate) check on 
   *                         occlusions is performed.
   * 
   * If a point is projected outside the image, or it is not possible to 
   * project the point or it is occluded, its coordinates are set to (-1, -1)
   */
  void projectPoints( const std::vector< _TPoint3D > &scene_pts, 
                      std::vector< _TPoint2D > &img_pts, 
                      bool check_occlusions = false );

  /**
   * @brief Provide a reference to the occlusion mask.
   *        After calling projectPoints() with check_occlusions setted to true, 
   *        it is possible to query the positions (i.e., an image mask)
   *        of the occluded points.
   * 
   * @return The (binary) image mask with highlighted the current positions of 
   *         the occlusions
   */  
  const cv::Mat & getOcclusionsMask() { return occ_mask_; };

private:
  
  PinholeCameraModel cam_model_;
  double r_quat_[4]; 
  double t_vec_[3];
  cv::Mat occ_mask_;
  bool parallelism_enabled_;
};


/* Implementation */


template < typename _TPoint3D, typename _TPoint2D > void PinholeSceneProjector<_TPoint3D, _TPoint2D > :: 
  projectPoints( const std::vector< _TPoint3D > &scene_pts, 
                  std::vector< _TPoint2D > &img_pts, 
                  bool check_occlusions )
{   
  int pts_size = scene_pts.size();
  img_pts.resize(pts_size);
  
  std::vector<double> scene_pts_z;
  scene_pts_z.resize(pts_size);
    
  if( cam_model_.hasDistCoeff() )
  {    
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      const double scene_pt[3] = { scene_pts[i].x, scene_pts[i].y, scene_pts[i].z };
      double proj_pt[2], depth;
      cam_model_.quatProject( r_quat_, t_vec_, scene_pt, proj_pt, depth );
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
      cam_model_.quatProjectWithoutDistortion<>(r_quat_, t_vec_, scene_pt, proj_pt, depth );
      img_pts[i] = _TPoint2D( proj_pt[0], proj_pt[1]);
      scene_pts_z[i] = depth;
    }
  }
  
  if( check_occlusions )
  {
    cv::Mat index_mask = cv::Mat_<int>(cam_model_.imgHeight(), cam_model_.imgWidth(), -1);
    occ_mask_ = cv::Mat_<uchar>(cam_model_.imgHeight(), cam_model_.imgWidth(), uchar(0));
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
}

};