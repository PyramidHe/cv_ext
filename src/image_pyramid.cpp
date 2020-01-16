#include <stdexcept>

#include "cv_ext/image_pyramid.h"
#include "cv_ext/memory.h"

using namespace cv;
using namespace cv_ext;
using namespace std;

ImagePyramid::ImagePyramid( const cv::Mat &img, int pyr_num_levels, int data_type, bool deep_copy,
                            cv_ext::MemoryAlignment align )
{
  create( img, pyr_num_levels, data_type, deep_copy, align);
}

void ImagePyramid::create( const Mat &img, int pyr_num_levels, int data_type, bool deep_copy,
                           MemoryAlignment align)
{
  if( pyr_num_levels < 1 )
    throw invalid_argument ( "ImagePyramid::Number of level must be greater or equal than 1" );
  
  scale_factor_ = 2.0; 
  gaussian_pyr_ = true;
  num_levels_ = pyr_num_levels;
  interp_type_ = cv_ext::INTERP_NEAREST_NEIGHBOR;

  buildPyr( img, data_type, deep_copy, align );
}

void ImagePyramid::createCustom ( const Mat& img, int pyr_num_levels, double pyr_scale_factor,
                                  int data_type, InterpolationType interp_type, bool deep_copy,
                                  MemoryAlignment align )
{
  
  if ( pyr_scale_factor <= 1.0 || pyr_scale_factor > 2.0 )
    throw invalid_argument ( "ImagePyramid::Pyramid scale factor must be in the range (1,2]" );
  
  if( pyr_num_levels < 1 )
    throw invalid_argument ( "ImagePyramid::Number of level must be greater or equal than 1" );

  scale_factor_ = pyr_scale_factor; 
  gaussian_pyr_ = false;
  num_levels_ = pyr_num_levels;
  interp_type_ = interp_type;

  buildPyr( img, data_type, deep_copy, align );
}

double ImagePyramid::getScale ( int level ) const
{
  if( level < 0 || level >= num_levels_ )
    throw invalid_argument("ImagePyramid::Scale index out of range");
  
  return scales_[level];
}

void cv_ext::ImagePyramid::buildPyr( const Mat& img, int data_type, bool deep_copy, MemoryAlignment align )
{    
  pyr_imgs_.clear();
  pyr_imgs_.reserve( num_levels_ );
  scales_.resize( num_levels_ );
  scales_[0] = 1.0;

  for ( int i = 1; i < num_levels_; i++ )
    scales_[i] = scales_[i-1]*scale_factor_;

  pyr_imgs_.emplace_back(img.size(), data_type, align);

  if( data_type < 0 || img.type() == data_type )
  {
    if( deep_copy )
      img.copyTo( pyr_imgs_[0] );
    else
      pyr_imgs_[0] = img;
  }
  else
    img.convertTo( pyr_imgs_[0], data_type );

  int last_level = num_levels_ - 1;

  // Scale down to obtain the required pyramid level
  if( gaussian_pyr_ )
  {
    // Use pyrDown() for scale factor 2
    for ( int i = 1; i <= last_level; i++ )
    {
      pyr_imgs_.emplace_back( align );
      pyrDown(pyr_imgs_[i-1], pyr_imgs_[i]);
    }
  }
  else
  {
    // ... otherwise, use resize()

    int interp_type;
    switch( interp_type_ )
    {
      case cv_ext::INTERP_NEAREST_NEIGHBOR:
        interp_type = INTER_NEAREST;
        break;
      case cv_ext::INTERP_BILINEAR:
        interp_type = INTER_LINEAR;
        break;
      case cv_ext::INTERP_BICUBIC:
        interp_type = INTER_CUBIC;
        break;
      default:
        interp_type = INTER_NEAREST;
        break;
    }
    
    for ( int i = 1; i <= last_level; i++ )
    {
      pyr_imgs_.emplace_back( align );
      double cur_scale = 1.0/scales_[i];
      Size cur_size( cvRound(img.cols*cur_scale), cvRound(img.rows*cur_scale));
      resize(pyr_imgs_[i-1], pyr_imgs_[i], cur_size, 0, 0, interp_type );
    }
  }
}
