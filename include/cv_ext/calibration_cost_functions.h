#pragma once

#include "Eigen/Core"
#include "ceres/ceres.h"
#include "ceres/rotation.h"
namespace cv_ext
{

struct CalibReprojectionError
{
  CalibReprojectionError( Eigen::Vector3d &pattern_pt, Eigen::Vector2d &observed_pt ) :
    pattern_pt(pattern_pt),
    observed_pt( observed_pt) {}

  template <typename T>
  bool operator()(const T* const camera,
                  const T* const pattern,
                  T* residuals) const
  {
    T ptn_pt[3] = {T(pattern_pt(0)), T(pattern_pt(1)), T(pattern_pt(2))},
      ref_cam_pt[3], cam_pt[3];

    // pattern[0,1,2] is the angle-axis rotation of the pattern respect to the reference camera.
    ceres::AngleAxisRotatePoint(pattern, ptn_pt, ref_cam_pt);

    // pattern[3,4,5] is the translation of the pattern respect to the reference camera.
    ref_cam_pt[0] += pattern[3];
    ref_cam_pt[1] += pattern[4];
    ref_cam_pt[2] += pattern[5];

    // camera[0,1,2] is the angle-axis rotation of the reference camera respect to the current camera.
    ceres::AngleAxisRotatePoint(camera, ref_cam_pt, cam_pt);

    // camera[3,4,5] is the translation of the reference camera respect to the current camera.
    cam_pt[0] += camera[3];
    cam_pt[1] += camera[4];
    cam_pt[2] += camera[5];

    // Canonical projection.
    T predicted_x = cam_pt[0] / cam_pt[2];
    T predicted_y = cam_pt[1] / cam_pt[2];

    // The error is the difference between the predicted and observed position.
    residuals[0] = predicted_x - T(observed_pt(0));
    residuals[1] = predicted_y - T(observed_pt(1));

    return true;
  }

  // Factory to hide the construction of the CostFunction object from
  // the client code.
  static ceres::CostFunction* Create( Eigen::Vector3d &pattern_pt,
                                      Eigen::Vector2d &observed_pt )
  {
    return (new ceres::AutoDiffCostFunction<CalibReprojectionError, 2, 6, 6>(
        new CalibReprojectionError( pattern_pt, observed_pt )));
  }

  Eigen::Vector3d pattern_pt;
  Eigen::Vector2d observed_pt;
};

struct CalibReferenceCalibReprojectionError
{
  CalibReferenceCalibReprojectionError( Eigen::Vector3d &pattern_pt, Eigen::Vector2d &observed_pt ) :
      pattern_pt(pattern_pt),
      observed_pt( observed_pt) {}

  template <typename T>
  bool operator()(const T* const pattern,
                  T* residuals) const
  {
    T ptn_pt[3] = {T(pattern_pt(0)), T(pattern_pt(1)), T(pattern_pt(2))},
        ref_cam_pt[3];

    // pattern[0,1,2] is the angle-axis rotation of the pattern respect to the reference camera.
    ceres::AngleAxisRotatePoint(pattern, ptn_pt, ref_cam_pt);

    // pattern[3,4,5] is the translation of the pattern respect to the reference camera.
    ref_cam_pt[0] += pattern[3];
    ref_cam_pt[1] += pattern[4];
    ref_cam_pt[2] += pattern[5];

    // Canonical projection.
    T predicted_x = ref_cam_pt[0] / ref_cam_pt[2];
    T predicted_y = ref_cam_pt[1] / ref_cam_pt[2];

    // The error is the difference between the predicted and observed position.
    residuals[0] = predicted_x - T(observed_pt(0));
    residuals[1] = predicted_y - T(observed_pt(1));

    return true;
  }

  // Factory to hide the construction of the CostFunction object from
  // the client code.
  static ceres::CostFunction* Create( Eigen::Vector3d &pattern_pt,
                                      Eigen::Vector2d &observed_pt )
  {
    return (new ceres::AutoDiffCostFunction<CalibReferenceCalibReprojectionError, 2, 6>(
        new CalibReferenceCalibReprojectionError( pattern_pt, observed_pt )));
  }

  Eigen::Vector3d pattern_pt;
  Eigen::Vector2d observed_pt;
};

}