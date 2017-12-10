#include "cv_ext/stereo_camera.h"

using namespace cv;
using namespace std;
using namespace cv_ext;

void StereoRectification::setCameraParameters ( const PinholeCameraModel cam_models[2], 
                                                const Mat& r_mat, const Mat& t_vec )
{
  if ( cam_models[0].imgSize() != cam_models[1].imgSize() )
    return;

  Mat camera_matrices[2], dist_coeffs[2];
  for ( int k = 0; k < 2; k++ )
  {
    camera_matrices[k] = cam_models[k].cameraMatrix();
    dist_coeffs[k] = cam_models[k].distorsionCoeff();
  }
  if ( cam_models[0].imgSize() != cam_models[1].imgSize() )
    return;

  float scale = 1.0/scale_factor_;
  Size image_size = cam_models[0].imgSize(), 
       out_image_size = Size(round(scale*image_size.width), round(scale*image_size.height));
  
  Mat r_mat1, r_mat2, proj_mat1, proj_mat2;

  cv::stereoRectify(camera_matrices[0], dist_coeffs[0], camera_matrices[1], dist_coeffs[1],
                    image_size, r_mat, t_vec, r_mat1, r_mat2, proj_mat1, proj_mat2, disp2depth_mat_,
                    0, scaling_param_, out_image_size, &rect_roi_[0], &rect_roi_[1]);

  //Precompute maps for cv::remap()
  initUndistortRectifyMap( camera_matrices[0], dist_coeffs[0], r_mat1, proj_mat1, image_size, CV_16SC2, 
                           rect_map_[0][0], rect_map_[0][1]);
  initUndistortRectifyMap( camera_matrices[1], dist_coeffs[1], r_mat2, proj_mat2, image_size, CV_16SC2, 
                           rect_map_[1][0], rect_map_[1][1]);
  
}

void StereoRectification::setScalingParameter ( double val )
{
  scaling_param_ = val;
  if( scaling_param_ < 0 || scaling_param_ > 1.0 )
    scaling_param_ = 0;
}

void StereoRectification::getRegionsOfInterest ( Rect roi[2] )
{
  for ( int k = 0; k < 2; k++ )
    roi[k] = rect_roi_[k];
}

void StereoRectification::rectifyImagePair ( const Mat imgs[2], Mat rect_imgs[2] )
{
  if( rect_map_[0][0].empty() || rect_map_[0][1].empty() || 
      rect_map_[1][0].empty() || rect_map_[1][1].empty() )
  {
    rect_imgs[0] = rect_imgs[1] = Mat();
    return;
  }
  
  for( int k = 0; k < 2; k++ )
    cv::remap(imgs[k], rect_imgs[k], rect_map_[k][0], rect_map_[k][1], INTER_LINEAR);
}
