#pragma once

#include <vector>
#include <opencv2/opencv.hpp>


namespace cv_ext
{

enum Interpolation{ NEAREST_NEIGHBOR, BILINEAR, BICUBIC };

class ImagePyramid
{
public:
  
  ImagePyramid();
  ImagePyramid( const cv::Mat &img, int pyr_levels, int pyr_img_type, bool deep_copy = true,
                double pyr_scale_factor = 2.0, Interpolation interp_type = BILINEAR );
  
  ~ImagePyramid() {};

  void setImage( const cv::Mat &img, int pyr_levels, int pyr_img_type, bool deep_copy = true,
                 double pyr_scale_factor = 2.0, Interpolation interp_type = BILINEAR );
  
  int numLevels() { return pyr_num_levels_; };
  double scaleFactor() { return pyr_scale_factor_; };
  
  const cv::Mat &getImageAt( int scale_index );
  double getScale( int scale_index ) const;
  
private:
  
  ImagePyramid ( const ImagePyramid& other );
  ImagePyramid& operator= ( const ImagePyramid& other );
  
  void computeScaleLevel( int scale_index );
  
  int pyr_num_levels_;
  double pyr_scale_factor_;
  
  std::vector<cv::Mat> pyr_imgs_;
  std::vector<double> scales_; 
  Interpolation interp_type_;
};

}
