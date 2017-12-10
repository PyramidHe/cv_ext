#include "cv_ext/stereo_camera.h"

using namespace cv;
using namespace std;
using namespace cv_ext;

void StereoRectification::setCameraParameters ( const PinholeCameraModel cam_models[2], 
                                                const Mat& r_mat, const Mat& t_vec )
{
  if ( cam_models[0].imgSize() != cam_models[1].imgSize() )
    return;

  for ( int k = 0; k < 2; k++ )
  {
    camera_matrices_[k] = cam_models[k].cameraMatrix();
    dist_coeffs_[k] = cam_models[k].distorsionCoeff();
  }
  if ( cam_models[0].imgSize() != cam_models[1].imgSize() )
    return;

  image_size_ = cam_models[0].imgSize();
  float scale = 1.0/scale_factor_; 
  out_image_size_ = Size(round(scale*image_size_.width), 
                         round(scale*image_size_.height));  
  
  r_mat_ = r_mat;
  t_vec_ = t_vec;
}

void StereoRectification::setImageScaleFacor ( double scale_factor )
{
  float scale = 1.0/scale_factor_; 
  out_image_size_ = Size(round(scale*image_size_.width), 
                         round(scale*image_size_.height));
}

void StereoRectification::setScalingParameter ( double val )
{
  scaling_param_ = val;
  if( scaling_param_ < 0 || scaling_param_ > 1.0 )
    scaling_param_ = 0;
}

void StereoRectification::update()
{
  Mat r_mat1, r_mat2, proj_mat1, proj_mat2;

  cv::stereoRectify(camera_matrices_[0], dist_coeffs_[0], camera_matrices_[1], dist_coeffs_[1],
                    image_size_, r_mat_, t_vec_, r_mat1, r_mat2, proj_mat1, proj_mat2, disp2depth_mat_,
                    0, scaling_param_, out_image_size_, &rect_roi_[0], &rect_roi_[1]);

  //Precompute maps for cv::remap()
  initUndistortRectifyMap( camera_matrices_[0], dist_coeffs_[0], r_mat1, proj_mat1, out_image_size_, CV_16SC2, 
                           rect_map_[0][0], rect_map_[0][1]);
  initUndistortRectifyMap( camera_matrices_[1], dist_coeffs_[1], r_mat2, proj_mat2, out_image_size_, CV_16SC2, 
                           rect_map_[1][0], rect_map_[1][1]);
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
