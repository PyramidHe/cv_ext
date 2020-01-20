#pragma once

#include <memory>
#include <mutex>
#include "cv_ext/image_pyramid.h"
#include <Eigen/Dense>
/* TODO
 * Add aligment to ImagePyramid
 * https://stackoverflow.com/questions/29986208/how-should-i-deal-with-mutexes-in-movable-types-in-c
 * Add docs
 *
 */
namespace cv_ext
{
/**
 * @brief ImageGradient is an utility class used to produce the partial derivatives, the gradient magnitude and
 *        the gradient orientation from an input image.
 *        It can provide also a gaussian pyramid representation of such operators, and it
 *        allows to specify the memory alignment (16, 32, 64, .. bytes).
 *
 * @tparam _align The internal data will be aligned at the requested boundary, see cv_ext::MemoryAlignment
 */
template < MemoryAlignment _align > class BasicImageGradient
{
public:

  BasicImageGradient() = default;

  BasicImageGradient( const cv::Mat &img, unsigned int pyr_levels = 1, double pyr_scale_factor = 2.0,
                      bool use_scharr_operator = true, bool deep_copy = true,
                      bool fast_magnitude = true, bool bgr_color_order = true );

  void create( const cv::Mat &img, unsigned int pyr_levels = 1, double pyr_scale_factor = 2.0,
               bool use_scharr_operator = true, bool deep_copy = true,
               bool fast_magnitude = true, bool bgr_color_order = true );

  BasicImageGradient( const BasicImageGradient &other ) = delete;
  BasicImageGradient ( BasicImageGradient &&other ) = default;
  BasicImageGradient & operator=( const BasicImageGradient &other ) = delete;

  virtual ~BasicImageGradient() = default;

  int numPyrLevels() const { return pyr_num_levels_; };
  double pyrScaleFactor() const { return pyr_scale_factor_; };
  double getPyrScale( int scale_index ) const { return gl_pyr_.getScale( scale_index ); };

  const cv::Mat &getIntensities( int scale_index = 0 );
  const cv::Mat &getGradientX( int scale_index = 0 );
  const cv::Mat &getGradientY( int scale_index = 0 );
  const cv::Mat &getGradientDirections( int scale_index = 0 );
  const cv::Mat &getGradientMagnitudes( int scale_index = 0 );

  std::vector<float> getIntensities( const cv::Mat &img_mask, int scale_index = 0 );
  std::vector<float> getGradientX( const cv::Mat &img_mask, int scale_index = 0 );
  std::vector<float> getGradientY( const cv::Mat &img_mask, int scale_index = 0 );
  std::vector<float> getGradientDirections( const cv::Mat &img_mask, int scale_index = 0 );
  std::vector<float> getGradientMagnitudes( const cv::Mat &img_mask, int scale_index = 0 );

  std::vector<float> getIntensities( const std::vector<cv::Point2f> &coords, int scale_index = 0,
                                     InterpolationType type = INTERP_BILINEAR );
  std::vector<float> getGradientX( const std::vector<cv::Point2f> &coords, int scale_index = 0,
                                    InterpolationType type = INTERP_BILINEAR );
  std::vector<float> getGradientY( const std::vector<cv::Point2f> &coords, int scale_index = 0,
                                    InterpolationType type = INTERP_BILINEAR );
  std::vector<float> getGradientDirections( const std::vector<cv::Point2f> &coords, int scale_index = 0,
                                            InterpolationType type = INTERP_BILINEAR  );
  std::vector<float> getGradientMagnitudes( const std::vector<cv::Point2f> &coords, int scale_index = 0,
                                            InterpolationType type = INTERP_BILINEAR  );

private:

  void setImage( const cv::Mat &img, bool deep_copy );
  void computeGradientImages( int scale_index );
  void computeGradientDirections( int scale_index );
  void computeGradientMagnitude( int scale_index );

  template <typename T> std::vector<float>
    getResultFromMask(const cv_ext::BasicAlignedMat < _align > &res_img, const cv::Mat &img_mask ) const;
  template <typename T> std::vector<float>
    getResultFromCordsNN( const cv_ext::BasicAlignedMat < _align > &res_img,
                          const std::vector<cv::Point2f> &coords ) const;
  template <typename T> std::vector<float>
    getResultFromCordsBL( const cv_ext::BasicAlignedMat < _align > &res_img,
                          const std::vector<cv::Point2f> &coords ) const;
  template <typename T> std::vector<float>
    getResultFromCordsBC( const cv_ext::BasicAlignedMat < _align > &res_img,
                          const std::vector<cv::Point2f> &coords ) const;

  std::recursive_mutex mutex_;
  
  int pyr_num_levels_ = 0;
  double pyr_scale_factor_ = 0.0;
  bool use_scharr_operator_ = true;
  bool fast_magnitude_ = true;
  bool bgr_color_order_ = true;
  
  BasicImagePyramid < _align > gl_pyr_;

  std::vector< cv_ext::BasicAlignedMat < _align > > dx_imgs_, dy_imgs_;
  std::vector< cv_ext::BasicAlignedMat < _align > > gradient_dir_imgs_;
  std::vector< cv_ext::BasicAlignedMat < _align > > gradient_mag_imgs_;
};

typedef BasicImageGradient<CV_EXT_DEFAULT_ALIGNMENT> ImageGradient;

}
