/*
 * cv_ext - openCV EXTensions
 *
 *  Copyright (c) 2020, Alberto Pretto <alberto.pretto@flexsight.eu>
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *  2. Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include <type_traits>
#include <omp.h>
#include <stdexcept>
#include <boost/concept_check.hpp>
#include <boost/shared_ptr.hpp>
#include <Eigen/Geometry>

#include "cv_ext/conversions.h"
#include "cv_ext/pinhole_camera_model.h"

namespace cv_ext
{

/** @brief Shared pointer typedef */
typedef boost::shared_ptr<class PinholeSceneProjector> PinholeSceneProjectorPtr;

/**
 * @brief Utility class used for perspective projection (using the pinhole model)
 *  
 * It is based on the PinholeCameraModel object. It can deals with occlusions between projected points
 * 
 */
class PinholeSceneProjector
{
 public:

  /**
   * @brief Constructor: just stores the parameters
   * 
   * @param[in] cam_model The camera model object
   */
  PinholeSceneProjector(const PinholeCameraModel &cam_model) :
      cam_model_(cam_model) {};

  //! @brief Provide the camera model object used for projection
  PinholeCameraModel cameraModel() const { return cam_model_; };

  /**
   * @brief Enable/disable parallelism for the projection algorithms
   * 
   * @param[in] enable If true, projection algorithms are run in a parallel region,
   *                   otherwise are run as a single thread
   */
  void enableParallelism(bool enable) { parallelism_enabled_ = enable; };

  //! @brief Return true is the projection algorithms are run in a parallel region
  bool isParallelismEnabled() const { return parallelism_enabled_; };

  /**
   * @brief Computes the ideal point coordinates observed by a normalized (canonical) camera from 
   *        a vector of image pixels coordinates observed by the real camera.
   * 
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   * 
   * @param[in] img_pts Input 2D image pixels coordinates
   * @param[out] norm_pts Output 2D normalized points coordinates
   */
  template<typename _TPoint2D>
  void normalizePoints(const std::vector<_TPoint2D> &img_pts,
                       std::vector<_TPoint2D> &norm_pts) const;

  /**
   * @brief Computes the real pixel coordinates observed by a real camera from
   *        a vector of points coordinates observed by the normalized (canonical) camera.
   * 
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   * 
   * @param[in] norm_pts Input 2D normalized points coordinates
   * @param[out] img_pts Output 2D image pixels coordinates
   */
  template<typename _TPoint2D>
  void denormalizePoints(const std::vector<_TPoint2D> &norm_pts,
                         std::vector<_TPoint2D> &img_pts) const;

  /**
   * @brief Projects a vector of 3D points in the image plane, assuming the point in the camera reference frame.
   *
   * @tparam _TPoint3D The 3D scene points type (e.g., cv::Point3d ). It should have x, y and z fields.
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   *
   * @param[in] scene_pts Input 3D scene points coordinates
   * @param[out] img_pts Output 2D image pixels coordinates
   * @param[in] check_occlusions If true, this function will take into account the occlusions between points
   *
   * If check_occlusions is set to true, the coordinates of points occluded by other points are set to (-1, -1)
 */
  template<typename _TPoint3D, typename _TPoint2D>
  void projectPoints_(const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                      bool check_occlusions = false) const;

  /**
   * @brief Projects a vector of 3D points in the image plane, assuming the point in the camera reference frame.
   *
   * @tparam _TPoint3D The 3D scene points type (e.g., cv::Point3d ). It should have x, y and z fields.
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   *
   * @param[in] scene_pts Input 3D scene points coordinates
   * @param[out] img_pts Output 2D image pixels coordinates
   * @param[out] occ_mask Output (binary) image mask with highlighted the current positions of the occlusions
   *
   * This function deals with occlusions between points, providing in output an occlusion mask.
   * The coordinates of occluded points are set to (-1, -1)
   */
  template<typename _TPoint3D, typename _TPoint2D>
  void projectPoints_(const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                      cv::Mat &occ_mask) const;

  /**
   * @brief Transform and projects a vector of 3D points in the image plane
   *
   * @tparam _T Transformation basic type (i.e., float or double)
   * @tparam _TPoint3D The 3D scene points type (e.g., cv::Point3d ). It should have x, y and z fields.
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   *
   * @param[in] r_mat 3x3 rotation matrix
   * @param[in] t_vec Translation vector
   * @param[in] scene_pts Input 3D scene points coordinates
   * @param[out] img_pts Output 2D image pixels coordinates
   * @param[in] check_occlusions If true, this function will take into account the occlusions between points
   *
   * If check_occlusions is set to true, the coordinates of points occluded by other points are set to (-1, -1)
   * @note If the transformation basic type _T (e.g., double) is different from the points basic type (e.g., float),
   * the transformation is cast to the points basic type.
 */
  template<typename _T, typename _TPoint3D, typename _TPoint2D>
  void rTProjectPoints(const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                       const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                       bool check_occlusions = false) const;

  /**
   * @brief Transform and projects a vector of 3D points in the image plane
   *
   * @tparam _T Transformation basic type (i.e., float or double)
   * @tparam _TPoint3D The 3D scene points type (e.g., cv::Point3d ). It should have x, y and z fields.
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   *
   * @param[in] r_mat 3x3 rotation matrix
   * @param[in] t_vec Translation vector
   * @param[in] scene_pts Input 3D scene points coordinates
   * @param[out] img_pts Output 2D image points coordinates
   * @param[out] occ_mask Output (binary) image mask with highlighted the current positions of the occlusions
   *
   * This function deals with occlusions between points, providing in output an occlusion mask.
   * The coordinates of occluded points are set to (-1, -1)
   * @note If the transformation basic type _T (e.g., double) is different from the points basic type (e.g., float),
   * the transformation is cast to the points basic type.
 */
  template<typename _T, typename _TPoint3D, typename _TPoint2D>
  void rTProjectPoints(const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                       const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                       cv::Mat &occ_mask) const;

  /**
   * @brief Projects a vector of 3D segments in the image plane, assuming the point in the camera reference frame.
   *
   * @tparam _TSeg3D The 3D scene segments type (e.g., cv::Vec6f ). with 6 elements and accessible with the [x] operator
   * @tparam _TSeg2D The 2D scene segments type (e.g., cv::Vec4f ). with 4 elements and accessible with the [x] operator
   *
   * @param[in] scene_segs Input 3D scene segments, represented by theirs start and end points
   * @param[out] img_segs Output 2D image segments, represented by theirs start and end points
   */
  template<typename _TSeg3D, typename _TSeg2D>
  void projectSegments_(const std::vector<_TSeg3D> &scene_segs, std::vector<_TSeg2D> &img_segs) const;

  /**
   * @brief Transform and projects a vector of 3D segments in the image plane
   *
   * @tparam _T Transformation basic type (i.e., float or double)
   * @tparam _TSeg3D The 3D scene segments type (e.g., cv::Vec6f ). with 6 elements and accessible with the [x] operator
   * @tparam _TSeg2D The 2D scene segments type (e.g., cv::Vec4f ). with 4 elements and accessible with the [x] operator
   *
   * @param[in] r_mat 3x3 rotation matrix
   * @param[in] t_vec Translation vector
   * @param[in] scene_segs Input 3D scene segments, represented by theirs start and end points
   * @param[out] img_segs Output 2D image segments, represented by theirs start and end points
   *
   * @note If the transformation basic type _T (e.g., double) is different from the segments basic type (e.g., float),
   * the transformation is cast to the points basic type.
   */
  template<typename _T, typename _TSeg3D, typename _TSeg2D>
  void rtProjectSegments(const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                         const std::vector<_TSeg3D> &scene_segs, std::vector<_TSeg2D> &img_segs) const;

  /**
   * @brief Back projects a vector of image pixels along with their depths into a vector of 3D scene points
   * 
   * @tparam _TPoint3D The 3D scene points type (e.g., cv::Point3d ). It should have x, y and z fields
   * @tparam _T Depths type (i.e., float or double)
   * @tparam _TPoint2D The image coordinates type (e.g., cv::Point2d ). It should have x and y fields
   * 
   * @param[in] img_pts Input 2D image pixels coordinates
   * @param[in] depths Input z coordinates (depths) of the image points: it should have the same size of img_pts
   * @param[out] scene_pt Output 3D scene points
   *
   * @note If the transformation basic type _T (e.g., double) is different from the segments basic type (e.g., float),
   * the transformation is cast to the points basic type.
   */
  template<typename _TPoint2D, typename _T, typename _TPoint3D>
  void backProjectPoints(const std::vector<_TPoint2D> &img_pts, const std::vector<_T> &depths,
                         std::vector<_TPoint3D> &scene_pts) const;

 private:

  template<typename _TPoint2D, typename _T>
  void checkOcclusions(std::vector<_TPoint2D> &img_pts, std::vector<_T> &scene_pts_z, cv::Mat occ_mask) const;

  template<typename _TPoint3D, typename _TPoint2D>
  void projectPoints(const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                     bool check_occlusions, cv::Mat occ_mask) const;

  template<typename _T, typename _TPoint3D, typename _TPoint2D>
  void rTProjectPoints(const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                       const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                       bool check_occlusions, cv::Mat occ_mask) const;

  PinholeCameraModel cam_model_;
  bool parallelism_enabled_ = false;
};

/* Implementation */

template<typename _TPoint2D>
void PinholeSceneProjector::normalizePoints(const std::vector<_TPoint2D> &img_pts,
                                            std::vector<_TPoint2D> &norm_pts) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(img_pts[0].x)>::type>::type _COMMON_T;

  cv_ext_assert((std::is_same<_COMMON_T, float>::value) ||
      (std::is_same<_COMMON_T, double>::value));
  cv_ext_assert((std::is_same<_COMMON_T, typename std::remove_reference<decltype(norm_pts[0].x)>::type>::value));
  int pts_size = img_pts.size();
  norm_pts.resize(pts_size);

  if (cam_model_.hasDistortion())
  {
#pragma omp parallel for if( parallelism_enabled_ )
    for (int i = 0; i < pts_size; i++)
    {
      cam_model_.template normalize(reinterpret_cast< const _COMMON_T *>( &(img_pts[i])),
                                    reinterpret_cast< _COMMON_T *>( &(norm_pts[i])));
    }
  } else
  {
#pragma omp parallel for if( parallelism_enabled_ )
    for (int i = 0; i < pts_size; i++)
    {
      cam_model_.template normalizeWithoutDistortion(reinterpret_cast< const _COMMON_T *>( &(img_pts[i])),
                                                     reinterpret_cast< _COMMON_T *>( &(norm_pts[i])));
    }
  }
}

template<typename _TPoint2D>
void PinholeSceneProjector::denormalizePoints(const std::vector<_TPoint2D> &norm_pts,
                                              std::vector<_TPoint2D> &img_pts) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(norm_pts[0].x)>::type>::type _COMMON_T;

  cv_ext_assert((std::is_same<_COMMON_T, float>::value) ||
      (std::is_same<_COMMON_T, double>::value));
  cv_ext_assert((std::is_same<_COMMON_T, typename std::remove_reference<decltype(img_pts[0].x)>::type>::value));

  int pts_size = norm_pts.size();
  img_pts.resize(pts_size);

  if (cam_model_.hasDistortion())
  {
#pragma omp parallel for if( parallelism_enabled_ )
    for (int i = 0; i < pts_size; i++)
    {
      cam_model_.template denormalize(reinterpret_cast< const _COMMON_T *>( &(norm_pts[i])),
                                      reinterpret_cast< _COMMON_T *>( &(img_pts[i])));
    }
  } else
  {
#pragma omp parallel for if( parallelism_enabled_ )
    for (int i = 0; i < pts_size; i++)
    {
      cam_model_.template denormalizeWithoutDistortion(reinterpret_cast< const _COMMON_T *>( &(norm_pts[i])),
                                                       reinterpret_cast< _COMMON_T *>( &(img_pts[i])));
    }
  }
}

template<typename _TPoint3D, typename _TPoint2D>
void PinholeSceneProjector::projectPoints_(const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                                           bool check_occlusions) const
{
  projectPoints(scene_pts, img_pts, check_occlusions, cv::Mat());

}

template<typename _TPoint3D, typename _TPoint2D>
void PinholeSceneProjector::projectPoints_(const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                                           cv::Mat &occ_mask) const
{
  occ_mask = cv::Mat_<uchar>(cam_model_.imgHeight(), cam_model_.imgWidth(), uchar(0));
  pProjectPoints(scene_pts, img_pts, true, occ_mask);
}

template<typename _T, typename _TPoint3D, typename _TPoint2D>
void PinholeSceneProjector::rTProjectPoints(const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                                            const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                                            bool check_occlusions) const
{
  rTProjectPoints(r_mat, t_vec, scene_pts, img_pts, check_occlusions, cv::Mat());
}

template<typename _T, typename _TPoint3D, typename _TPoint2D>
void PinholeSceneProjector::rTProjectPoints(const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                                            const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                                            cv::Mat &occ_mask) const
{
  occ_mask = cv::Mat_<uchar>(cam_model_.imgHeight(), cam_model_.imgWidth(), uchar(0));
  rTProjectPoints(r_mat, t_vec, scene_pts, img_pts, true, occ_mask);

}

template<typename _TSeg3D, typename _TSeg2D>
void PinholeSceneProjector::projectSegments_( const std::vector<_TSeg3D> &scene_segs,
                                              std::vector<_TSeg2D> &img_segs) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(scene_segs[0][0])>::type>::type _COMMON_T;

  cv_ext_assert( (std::is_same< _COMMON_T, float >::value) ||
      (std::is_same< _COMMON_T, double >::value) );
  cv_ext_assert( (std::is_same< _COMMON_T, typename std::remove_reference<decltype(img_segs[0][0])>::type >::value) );

  int segs_size = scene_segs.size();
  img_segs.resize(segs_size);

  if( cam_model_.hasDistortion() )
  {
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < segs_size; i++)
    {
      cam_model_.template project( reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][0]) ),
                                   reinterpret_cast< _COMMON_T *>( &(img_segs[i][0]) ) );
      cam_model_.template project( reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][3]) ),
                                   reinterpret_cast< _COMMON_T *>( &(img_segs[i][2]) ) );
    }
  }
  else
  {
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < segs_size; i++)
    {
      cam_model_.template projectWithoutDistortion( reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][0]) ),
                                                    reinterpret_cast< _COMMON_T *>( &(img_segs[i][0]) ) );
      cam_model_.template projectWithoutDistortion( reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][3]) ),
                                                    reinterpret_cast< _COMMON_T *>( &(img_segs[i][2]) ) );
    }
  }
}

template < typename _T, typename _TSeg3D, typename _TSeg2D >
void PinholeSceneProjector::rtProjectSegments( const Eigen::Matrix< _T, 3, 3 > &r_mat,
                                               const Eigen::Matrix< _T, 3, 1 > &t_vec,
                                               const std::vector< _TSeg3D > &scene_segs,
                                               std::vector< _TSeg2D > &img_segs ) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(scene_segs[0][0])>::type>::type _COMMON_T;

  cv_ext_assert( (std::is_same< _COMMON_T, float >::value) ||
                 (std::is_same< _COMMON_T, double >::value) );
  cv_ext_assert( (std::is_same< _COMMON_T, typename std::remove_reference<decltype(img_segs[0][0])>::type >::value) );

  Eigen::Matrix< _COMMON_T, 3, 3 > tmp_r_mat = r_mat.template cast <_COMMON_T> ();
  Eigen::Matrix< _COMMON_T, 3, 1 > tmp_t_vec = t_vec.template cast <_COMMON_T> ();

  int segs_size = scene_segs.size();
  img_segs.resize(segs_size);
  
  if( cam_model_.hasDistortion() )
  {    
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < segs_size; i++)
    {
      cam_model_.template rTProject( tmp_r_mat, tmp_t_vec,
                                     reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][0]) ),
                                     reinterpret_cast< _COMMON_T *>( &(img_segs[i][0]) ) );
      cam_model_.template rTProject( tmp_r_mat, tmp_t_vec,
                                     reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][3]) ),
                                     reinterpret_cast< _COMMON_T *>( &(img_segs[i][2]) ) );
    }
  }
  else
  {
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < segs_size; i++)
    {
      cam_model_.template rTProjectWithoutDistortion( tmp_r_mat, tmp_t_vec,
                                                      reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][0]) ),
                                                      reinterpret_cast< _COMMON_T *>( &(img_segs[i][0]) ) );
      cam_model_.template rTProjectWithoutDistortion( tmp_r_mat, tmp_t_vec,
                                                      reinterpret_cast< const _COMMON_T *>( &(scene_segs[i][3]) ),
                                                      reinterpret_cast< _COMMON_T *>( &(img_segs[i][2]) ) );
    }
  }
}

template < typename _TPoint2D, typename _T, typename _TPoint3D >
void PinholeSceneProjector::backProjectPoints(const std::vector<_TPoint2D > &img_pts,
                                              const std::vector< _T > &depths,
                                              std::vector< _TPoint3D > &scene_pts ) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(img_pts[0].x)>::type>::type _COMMON_T;

  cv_ext_assert(img_pts.size() == depths.size() );
  cv_ext_assert( (std::is_same< _COMMON_T, float >::value) ||
                 (std::is_same< _COMMON_T, double >::value) );
  cv_ext_assert( (std::is_same< _COMMON_T, typename std::remove_reference<decltype(scene_pts[0].x)>::type >::value) );
  cv_ext_assert( (std::is_same< _COMMON_T, _T>::value) );


  int pts_size = img_pts.size();
  scene_pts.resize(pts_size);
    
  if( cam_model_.hasDistortion() )
  {    
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      cam_model_.template backProject( reinterpret_cast< const _COMMON_T *>( &(img_pts[i]) ),
                                       static_cast<const _COMMON_T>(depths[i]),
                                       reinterpret_cast< _COMMON_T *>( &(scene_pts[i]) ) );
    }
  }
  else
  {
    #pragma omp parallel for if( parallelism_enabled_ )
    for( int i = 0; i < pts_size; i++)
    {
      cam_model_.template backProjectWithoutDistortion( reinterpret_cast< const _COMMON_T *>( &(img_pts[i]) ),
                                                        static_cast< const _COMMON_T>(depths[i]),
                                                        reinterpret_cast< _COMMON_T *>( &(scene_pts[i]) ) );
    }
  }  
}

template < typename _TPoint2D, typename _T >
void PinholeSceneProjector::checkOcclusions( std::vector<_TPoint2D> &img_pts, std::vector<_T> &scene_pts_z,
                                             cv::Mat occ_mask ) const
{
  cv::Mat index_mask = cv::Mat_<int>(cam_model_.imgHeight(), cam_model_.imgWidth(), -1);
  bool has_mask = !occ_mask.empty();

  for( int i = 0; i < static_cast<int>(img_pts.size()); i++)
  {
    int x = cvRound(img_pts[i].x), y = cvRound(img_pts[i].y);
    if( static_cast<unsigned int>(x) < static_cast<unsigned int>(cam_model_.imgWidth()) &&
        static_cast<unsigned int>(y) < static_cast<unsigned int>(cam_model_.imgHeight()) )
    {
      int selected_idx = index_mask.at<int>(y,x);
      if( selected_idx < 0 )
        index_mask.at<int>(y,x) = i;
      else if( scene_pts_z[i] != scene_pts_z[selected_idx] )
      {
        // Occlusion
        if( scene_pts_z[i] < scene_pts_z[selected_idx] )
        {
          img_pts[selected_idx] = _TPoint2D(-1, -1 );
          index_mask.at<int>(y,x) = i;
        }
        else
          img_pts[i] = _TPoint2D(-1, -1 );

        if( has_mask )
          occ_mask.at<uchar>(y,x) = 255;
      }
    }
  }
}

template < typename _TPoint3D, typename _TPoint2D >
void PinholeSceneProjector::projectPoints( const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                                           bool check_occlusions, cv::Mat occ_mask) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(scene_pts[0].x)>::type>::type _COMMON_T;

  cv_ext_assert( (std::is_same< _COMMON_T, float >::value) ||
      (std::is_same< _COMMON_T, double >::value) );
  cv_ext_assert( (std::is_same< _COMMON_T, typename std::remove_reference<decltype(img_pts[0].x)>::type >::value) );

  int pts_size = scene_pts.size();
  img_pts.resize(pts_size);

  if( check_occlusions )
  {
    std::vector<_COMMON_T> scene_pts_z;
    scene_pts_z.resize(pts_size);

    if( cam_model_.hasDistortion() )
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template project( reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                     reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ), scene_pts_z[i] );
      }
    }
    else
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template projectWithoutDistortion( reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                                      reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ), scene_pts_z[i] );
      }
    }
    checkOcclusions( img_pts, scene_pts_z, occ_mask );
  }
  else
  {
    if( cam_model_.hasDistortion() )
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template project( reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                     reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ) );
      }
    }
    else
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template projectWithoutDistortion( reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                                      reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ) );
      }
    }
  }
}

template < typename _T, typename _TPoint3D, typename _TPoint2D >
void PinholeSceneProjector::rTProjectPoints( const Eigen::Matrix<_T, 3, 3> &r_mat, const Eigen::Matrix<_T, 3, 1> &t_vec,
                                             const std::vector<_TPoint3D> &scene_pts, std::vector<_TPoint2D> &img_pts,
                                             bool check_occlusions, cv::Mat occ_mask ) const
{
  typedef typename std::remove_const<typename std::remove_reference<decltype(scene_pts[0].x)>::type>::type _COMMON_T;

  cv_ext_assert( (std::is_same< _COMMON_T, float >::value) ||
      (std::is_same< _COMMON_T, double >::value) );
  cv_ext_assert( (std::is_same< _COMMON_T, typename std::remove_reference<decltype(img_pts[0].x)>::type >::value) );

  Eigen::Matrix< _COMMON_T, 3, 3 > tmp_r_mat = r_mat.template cast <_COMMON_T> ();
  Eigen::Matrix< _COMMON_T, 3, 1 > tmp_t_vec = t_vec.template cast <_COMMON_T> ();

  int pts_size = scene_pts.size();
  img_pts.resize(pts_size);

  if( check_occlusions )
  {
    std::vector<_COMMON_T> scene_pts_z;
    scene_pts_z.resize(pts_size);

    if( cam_model_.hasDistortion() )
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template rTProject( tmp_r_mat, tmp_t_vec,
                                       reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                       reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ), scene_pts_z[i] );
      }
    }
    else
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template rTProjectWithoutDistortion( tmp_r_mat, tmp_t_vec,
                                                        reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                                        reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ), scene_pts_z[i] );
      }
    }
    checkOcclusions( img_pts, scene_pts_z, occ_mask );
  }
  else
  {
    if( cam_model_.hasDistortion() )
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template rTProject( tmp_r_mat, tmp_t_vec,
                                       reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                       reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ) );
      }
    }
    else
    {
      #pragma omp parallel for if( parallelism_enabled_ )
      for( int i = 0; i < pts_size; i++)
      {
        cam_model_.template rTProjectWithoutDistortion( tmp_r_mat, tmp_t_vec,
                                                        reinterpret_cast< const _COMMON_T *>( &(scene_pts[i]) ),
                                                        reinterpret_cast< _COMMON_T *>( &(img_pts[i]) ) );
      }
    }
  }
}

}