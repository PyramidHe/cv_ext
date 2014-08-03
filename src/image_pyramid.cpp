#include <stdexcept>

#include "cv_ext/image_pyramid.h"

using namespace cv_ext;

ImagePyramid::ImagePyramid() :
  pyr_num_levels_(0),
  pyr_scale_factor_(0.0),
  interp_type_(NEAREST_NEIGHBOR) {}

ImagePyramid::ImagePyramid( const cv::Mat &img, int pyr_levels, int pyr_img_type,
                            bool deep_copy, double pyr_scale_factor, Interpolation interp_type )
{
  setImage ( img, pyr_levels, pyr_img_type, deep_copy, pyr_scale_factor, interp_type );
}

void ImagePyramid::setImage ( const cv::Mat& img, int pyr_levels, int pyr_img_type, 
                              bool deep_copy, double pyr_scale_factor, Interpolation interp_type )
{
  pyr_num_levels_ = pyr_levels; 
  if(pyr_num_levels_ < 1 ) pyr_num_levels_ = 1;
  
  pyr_scale_factor_ = pyr_scale_factor; 
  if( pyr_scale_factor_ < 1.0 ) pyr_scale_factor_ = 1.0;
  
  pyr_imgs_.clear();
  scales_.clear();
  
  pyr_imgs_.resize(pyr_levels);
  scales_.resize(pyr_levels);
  
  scales_[0] = 1.0;
  for ( int i = 1; i < pyr_num_levels_; i++ )
    scales_[i] = scales_[i-1]*pyr_scale_factor_;
  
  interp_type_ = interp_type;
  
  if( img.type() == pyr_img_type )
  {
    if( deep_copy )
      pyr_imgs_[0] = img.clone();
    else
      pyr_imgs_[0] = cv::Mat(img);
  }
  else
    img.convertTo( pyr_imgs_[0], pyr_img_type );
}

double ImagePyramid::getScale ( int scale_index ) const
{
  if( scale_index >= pyr_num_levels_ )
    throw std::invalid_argument("The scale index is too high!");
  
  return scales_[scale_index];
}


const cv::Mat& ImagePyramid::getImageAt ( int scale_index )
{
  if( scale_index >= pyr_num_levels_ )
    throw std::invalid_argument("The scale index is too high!");
  
  if( pyr_imgs_[scale_index].empty() )
    computeScaleLevel( scale_index );
  return pyr_imgs_[scale_index];
}

void ImagePyramid::computeScaleLevel ( int scale_index )
{
  // Scale down to obtain the required pyramid level
  if( pyr_scale_factor_ == 2.0 && interp_type_ == BILINEAR )
  {
    // Use pyrDown() for scale factor 2 and linear interpolation...
    for ( int i = 1; i <= scale_index; i++ )
    {
      if( pyr_imgs_[i].empty() )
        cv::pyrDown(pyr_imgs_[i-1], pyr_imgs_[i]);
    }
  }
  else
  {
    // ... otherwise, use resize()
    int interp_type;
    switch( interp_type_ )
    {
      case NEAREST_NEIGHBOR:
        interp_type = cv::INTER_NEAREST;
        break;
      case BILINEAR:
        interp_type = cv::INTER_LINEAR;
        break;
      case BICUBIC:
        interp_type = cv::INTER_CUBIC;
        break;
    }
    
    for ( int i = 1; i <= scale_index; i++ )
    {
      double scale = 1.0/scales_[i];
      if( pyr_imgs_[i].empty() )
        cv::resize(pyr_imgs_[0], pyr_imgs_[i], cv::Size(0,0), scale, scale, interp_type );
    }
  }
}
