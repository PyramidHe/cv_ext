#include "cv_ext/image_gradient.h"

#include <stdexcept>
#include <limits>

#include "cv_ext/interpolations.h"
#include "cv_ext/debug_tools.h"

using namespace cv_ext;

template class cv_ext::BasicImageGradient<MEM_ALIGN_NONE>;
template class cv_ext::BasicImageGradient<MEM_ALIGN_16>;
template class cv_ext::BasicImageGradient<MEM_ALIGN_32>;
template class cv_ext::BasicImageGradient<MEM_ALIGN_64>;
template class cv_ext::BasicImageGradient<MEM_ALIGN_128>;
template class cv_ext::BasicImageGradient<MEM_ALIGN_256>;
template class cv_ext::BasicImageGradient<MEM_ALIGN_512>;

template < MemoryAlignment _align >
  BasicImageGradient< _align > :: BasicImageGradient( const cv::Mat &img, unsigned int pyr_levels,
                                                      double pyr_scale_factor, bool use_scharr_operator,
                                                      bool fast_magnitude, bool deep_copy, bool bgr_color_order )
{
  create( img, pyr_levels, pyr_scale_factor, use_scharr_operator, fast_magnitude, deep_copy, bgr_color_order );
}

template < MemoryAlignment _align >
  BasicImageGradient< _align > :: BasicImageGradient ( BasicImageGradient &&other ) :
    pyr_num_levels_(std::move(other.pyr_num_levels_)),
    pyr_scale_factor_(std::move(other.pyr_scale_factor_)),
    use_scharr_operator_(std::move(other.use_scharr_operator_)),
    fast_magnitude_(std::move(other.fast_magnitude_)),
    bgr_color_order_(std::move(other.bgr_color_order_)),

    gl_pyr_(std::move(other.gl_pyr_)),
    dx_imgs_(std::move(other.dx_imgs_)),
    dy_imgs_(std::move(other.dy_imgs_)),
    gradient_dir_imgs_(std::move(other.gradient_dir_imgs_)),
    gradient_mag_imgs_(std::move(other.gradient_mag_imgs_))
{}

template < MemoryAlignment _align >
  void BasicImageGradient< _align > :: create( const cv::Mat &img, unsigned int pyr_levels,
                                               double pyr_scale_factor, bool use_scharr_operator,
                                               bool fast_magnitude, bool deep_copy, bool bgr_color_order )
{
  if( !img.rows || !img.cols || ( img.channels() != 3 && img.channels() != 1 ) )
    throw std::invalid_argument( "BasicImageGradient:: Unsopported image:"
                                 "supported only images with 1 (i.e., grey levels)"
                                 "or 3 channels (i.e., BGR or RGB)" );

  pyr_num_levels_ = pyr_levels;
  if(pyr_num_levels_ < 1 ) pyr_num_levels_ = 1;
  pyr_scale_factor_ = pyr_scale_factor;
  if( pyr_scale_factor_ < 1.0 || pyr_scale_factor_ > 2.0 ) pyr_scale_factor_ = 2.0;

  use_scharr_operator_ = use_scharr_operator;
  fast_magnitude_ = fast_magnitude;
  bgr_color_order_ = bgr_color_order;

  dx_imgs_.clear();
  dy_imgs_.clear();
  gradient_dir_imgs_.clear();
  gradient_mag_imgs_.clear();

  dx_imgs_.resize( pyr_num_levels_ );
  dy_imgs_.resize( pyr_num_levels_ );
  gradient_dir_imgs_.resize( pyr_num_levels_ );
  gradient_ori_imgs_.resize( pyr_num_levels_ );
  gradient_mag_imgs_.resize( pyr_num_levels_ );

  setImage( img, deep_copy );
}

template < MemoryAlignment _align >
  void BasicImageGradient< _align > :: setImage( const cv::Mat& img, bool deep_copy )
{
  if( pyr_scale_factor_ == 2.0 )
  {
    if( img.channels() == 3 )
    {
      cv_ext::BasicAlignedMat < _align > gl_img( img.size(), cv::DataType<float>::type );
      cv::cvtColor( img, gl_img, bgr_color_order_?cv::COLOR_BGR2GRAY:cv::COLOR_RGB2GRAY );
      gl_pyr_.create( gl_img, pyr_num_levels_, cv::DataType<cv::Vec3f>::type, false );
    }
    else
    {
      // GL input -> initialize only the GL pyramids
      gl_pyr_.create( img, pyr_num_levels_, cv::DataType<cv::Vec3f>::type, deep_copy );
    }
  }
  else
  {
    if( img.channels() == 3 )
    {
      cv_ext::BasicAlignedMat < _align > gl_img( img.size(), cv::DataType<float>::type );
      cv::cvtColor( img, gl_img, bgr_color_order_?cv::COLOR_BGR2GRAY:cv::COLOR_RGB2GRAY );
      gl_pyr_.createCustom( gl_img, pyr_num_levels_, pyr_scale_factor_,
                            cv::DataType<float>::type, INTERP_BILINEAR, false );
    }
    else
    {
      // GL input -> initialize only the GL pyramids
      gl_pyr_.createCustom( img, pyr_num_levels_, pyr_scale_factor_,
                            cv::DataType<float>::type, INTERP_BILINEAR, deep_copy );
    }
  }
}

template < MemoryAlignment _align >
  void BasicImageGradient< _align > :: computeGradientImages( int scale_index )
{
  if( use_scharr_operator_ )
  {
    cv::Scharr( getIntensities( scale_index ), dx_imgs_[scale_index], cv::DataType<float>::type, 1, 0 );
    cv::Scharr( getIntensities( scale_index ), dy_imgs_[scale_index], cv::DataType<float>::type, 0, 1 );
  }
  else
  {
    cv::Sobel( getIntensities( scale_index ), dx_imgs_[scale_index], cv::DataType<float>::type, 1, 0, 3);
    cv::Sobel( getIntensities( scale_index ), dy_imgs_[scale_index], cv::DataType<float>::type, 0, 1, 3);
  }
}

template < MemoryAlignment _align >
  void BasicImageGradient< _align > :: computeGradientDirections(int scale_index )
{
  if( dx_imgs_[scale_index].empty() || dy_imgs_[scale_index].empty() )
    computeGradientImages( scale_index );

  gradient_dir_imgs_[scale_index].create( dx_imgs_[scale_index].size(), cv::DataType<float>::type );

  int width = dx_imgs_[scale_index].cols, height = dx_imgs_[scale_index].rows;

  for( int y = 0; y < height; y++)
  {
    const float *dx_p = dx_imgs_[scale_index].template ptr<float>(y),
                *dy_p = dy_imgs_[scale_index].template ptr<float>(y);
    float *dir_p = gradient_dir_imgs_[scale_index].template ptr<float>(y);
    for( int x = 0; x < width; x++, dx_p++, dy_p++, dir_p++)
    {
      if( *dx_p || *dy_p )
        *dir_p = atan(*dy_p / *dx_p);
      else
        *dir_p = 0.0f;
    }
  }
}

template < MemoryAlignment _align >
void BasicImageGradient< _align > ::computeGradientOrientations( int scale_index )
{
  if( dx_imgs_[scale_index].empty() || dy_imgs_[scale_index].empty() )
    computeGradientImages( scale_index );

  gradient_ori_imgs_[scale_index].create( dx_imgs_[scale_index].size(), cv::DataType<float>::type );

  int width = dx_imgs_[scale_index].cols, height = dx_imgs_[scale_index].rows;

  for( int y = 0; y < height; y++)
  {
    const float *dx_p = dx_imgs_[scale_index].template ptr<float>(y),
        *dy_p = dy_imgs_[scale_index].template ptr<float>(y);
    float *ori_p = gradient_ori_imgs_[scale_index].template ptr<float>(y);
    for( int x = 0; x < width; x++, dx_p++, dy_p++, ori_p++)
    {
      if( *dx_p || *dy_p )
        *ori_p = atan2(*dy_p, *dx_p);
      else
        *ori_p = 0.0f;
    }
  }
}

template < MemoryAlignment _align >
  void BasicImageGradient< _align > :: computeGradientMagnitude( int scale_index )
{
  if( dx_imgs_[scale_index].empty() || dy_imgs_[scale_index].empty() )
    computeGradientImages( scale_index );

  cv_ext::BasicAlignedMat < _align > gradient_mag_img;

  if( fast_magnitude_ )
  {
    cv_ext::BasicAlignedMat < _align > abs_dx_img( dx_imgs_[scale_index].size(), dx_imgs_[scale_index].type() ),
                                       abs_dy_img( dy_imgs_[scale_index].size(), dy_imgs_[scale_index].type() );
    // Compute the (abs) magnitude image, a quickest version that avoids to use the sqrt() operator
    // Here we are not using cv::abs() to avoid unaligned re-allocations
    cv::absdiff(dx_imgs_[scale_index], cv::Scalar::all(0), abs_dx_img);
    cv::absdiff(dy_imgs_[scale_index], cv::Scalar::all(0), abs_dy_img);

    cv::add(abs_dx_img, abs_dy_img, gradient_mag_img );
  }
  else
  {
    cv::magnitude(dx_imgs_[scale_index], dy_imgs_[scale_index], gradient_mag_img);
  }

  cv::normalize(gradient_mag_img, gradient_mag_imgs_[scale_index], 0, 1.0, cv::NORM_MINMAX, cv::DataType<float>::type);
}

template < MemoryAlignment _align >
  const cv::Mat & BasicImageGradient< _align > :: getIntensities( int scale_index )
{
  return gl_pyr_[scale_index ];
}

template < MemoryAlignment _align >
  const cv::Mat &BasicImageGradient< _align >::getGradientX(int scale_index )
{
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if( dx_imgs_[scale_index].empty() )
    computeGradientImages( scale_index );

  return dx_imgs_[scale_index ];
}

template < MemoryAlignment _align >
  const cv::Mat &BasicImageGradient< _align >::getGradientY( int scale_index )
{
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if( dy_imgs_[scale_index].empty() )
    computeGradientImages( scale_index );

  return dy_imgs_[scale_index ];
}

template < MemoryAlignment _align >
  const cv::Mat & BasicImageGradient< _align > :: getGradientDirections( int scale_index )
{
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if( gradient_dir_imgs_[scale_index].empty() )
    computeGradientDirections( scale_index );
  return gradient_dir_imgs_[scale_index];
}

template < MemoryAlignment _align >
const cv::Mat & BasicImageGradient< _align > :: getGradientOrientations( int scale_index )
{
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if( gradient_ori_imgs_[scale_index].empty() )
    computeGradientOrientations( scale_index );
  return gradient_ori_imgs_[scale_index];
}

template < MemoryAlignment _align >
  const cv::Mat & BasicImageGradient< _align > :: getGradientMagnitudes( int scale_index )
{
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if( gradient_mag_imgs_[scale_index].empty() )
    computeGradientMagnitude( scale_index );
  return gradient_mag_imgs_[scale_index];
}

template < MemoryAlignment _align >
  std::vector<float> BasicImageGradient< _align > :: getIntensities( const std::vector<cv::Point2f> &coords,
                                                           int scale_index, InterpolationType type )
{
  if( type == INTERP_NEAREST_NEIGHBOR )
    return getResultFromCordsNN<float>( getIntensities( scale_index ), coords );
  else if( type == INTERP_BILINEAR )
    return getResultFromCordsBL<float>( getIntensities( scale_index ), coords );
  else if( type == INTERP_BICUBIC )
    return getResultFromCordsBC<float>( getIntensities( scale_index ), coords );
  else
    throw std::invalid_argument("BasicImageGradient::getIntensities : Unknown interpolation type");
}

template < MemoryAlignment _align >
  std::vector<float> BasicImageGradient< _align >::getGradientX( const std::vector<cv::Point2f> &coords,
                                                                 int scale_index, InterpolationType type)
{
  if( type == INTERP_NEAREST_NEIGHBOR )
    return getResultFromCordsNN<float>( getGradientX( scale_index ), coords );
  else if( type == INTERP_BILINEAR )
    return getResultFromCordsBL<float>( getGradientX( scale_index ), coords );
  else if( type == INTERP_BICUBIC )
    return getResultFromCordsBC<float>( getGradientX( scale_index ), coords );
  else
    throw std::invalid_argument("BasicImageGradient::getGradientX : Unknown interpolation type");
}

template < MemoryAlignment _align >
  std::vector<float> BasicImageGradient< _align >::getGradientY( const std::vector<cv::Point2f> &coords,
                                                                 int scale_index, InterpolationType type)
{
  if( type == INTERP_NEAREST_NEIGHBOR )
    return getResultFromCordsNN<float>( getGradientY( scale_index ), coords );
  else if( type == INTERP_BILINEAR )
    return getResultFromCordsBL<float>( getGradientY( scale_index ), coords );
  else if( type == INTERP_BICUBIC )
    return getResultFromCordsBC<float>( getGradientY( scale_index ), coords );
  else
    throw std::invalid_argument("BasicImageGradient::getGradientY : Unknown interpolation type");
}

template < MemoryAlignment _align >
  std::vector<float> BasicImageGradient< _align > :: getGradientDirections( const std::vector<cv::Point2f> &coords,
                                                                            int scale_index, InterpolationType type )
{
  if( type == INTERP_NEAREST_NEIGHBOR )
    return getResultFromCordsNN<float>( getGradientDirections( scale_index ), coords );
  else if( type == INTERP_BILINEAR )
    return getResultFromCordsBL<float>( getGradientDirections( scale_index ), coords );
  else if( type == INTERP_BICUBIC )
    return getResultFromCordsBC<float>( getGradientDirections( scale_index ), coords );
  else
    throw std::invalid_argument("BasicImageGradient::getGradientDirections : Unknown interpolation type");
}

template < MemoryAlignment _align >
std::vector<float> BasicImageGradient< _align > :: getGradientOrientations( const std::vector<cv::Point2f> &coords,
                                                                            int scale_index, InterpolationType type )
{
  if( type == INTERP_NEAREST_NEIGHBOR )
    return getResultFromCordsNN<float>( getGradientOrientations( scale_index ), coords );
  else if( type == INTERP_BILINEAR )
    return getResultFromCordsBL<float>( getGradientOrientations( scale_index ), coords );
  else if( type == INTERP_BICUBIC )
    return getResultFromCordsBC<float>( getGradientOrientations( scale_index ), coords );
  else
    throw std::invalid_argument("BasicImageGradient::getGradientOrientations : Unknown interpolation type");
}

template < MemoryAlignment _align >
  std::vector<float> BasicImageGradient< _align > :: getGradientMagnitudes( const std::vector<cv::Point2f> &coords,
                                                                            int scale_index, InterpolationType type )
{
  if( type == INTERP_NEAREST_NEIGHBOR )
    return getResultFromCordsNN<float>( getGradientMagnitudes( scale_index ), coords );
  else if( type == INTERP_BILINEAR )
    return getResultFromCordsBL<float>( getGradientMagnitudes( scale_index ), coords );
  else if( type == INTERP_BICUBIC )
    return getResultFromCordsBC<float>( getGradientMagnitudes( scale_index ), coords );
  else
    throw std::invalid_argument("BasicImageGradient::getGradientMagnitudes : Unknown interpolation type");
}

template < MemoryAlignment _align >
  template <typename T> std::vector<float>
    BasicImageGradient< _align > :: getResultFromCordsNN( const BasicAlignedMat < _align > &res_img,
                                                          const std::vector<cv::Point2f> &coords ) const
{
  int v_size = coords.size();
  std::vector<float> res_vec(v_size );

  for( int i = 0; i < v_size; i++ )
  {
    const cv::Point2f &coord = coords.at(i);
    const int x = cvRound(coord.x), y = cvRound(coord.y);
    if( x >= 0 && y >= 0 && x < res_img.cols && y < res_img.rows )
      res_vec[i] = static_cast<float>(res_img.template at<T> (y, x ) );
    else
      res_vec[i] =  OUT_OF_IMG_VAL;
  }
  
  return res_vec;
}

template < MemoryAlignment _align >
  template <typename T> std::vector<float>
    BasicImageGradient< _align > :: getResultFromCordsBL( const BasicAlignedMat < _align > &res_img,
                                                          const std::vector<cv::Point2f> &coords ) const
{
  int v_size = coords.size();
  std::vector<float> res_vec(v_size );

  for( int i = 0; i < v_size; i++ )
  {
    const cv::Point2f &coord = coords.at(i);
    const float &x = coord.x, &y = coord.y,
                w = static_cast<float>(res_img.cols) - 1.0f,
                h = static_cast<float>(res_img.rows) - 1.0f;
    if( x >= 1.0f && y >= 1.0f && x < w && y < h )
      res_vec[i] =  bilinearInterp<T>(res_img, x, y );
    else
      res_vec[i] =  OUT_OF_IMG_VAL;
  }
  
  return res_vec;
}

template < MemoryAlignment _align >
  template <typename T> std::vector<float>
      BasicImageGradient< _align > :: getResultFromCordsBC( const BasicAlignedMat < _align > &res_img,
                                                            const std::vector<cv::Point2f> &coords ) const
{
  int v_size = coords.size();
  std::vector<float> res_vec(v_size );

  for( int i = 0; i < v_size; i++ )
  {
    const cv::Point2f &coord = coords.at(i);
    const float &x = coord.x, &y = coord.y,
        w = static_cast<float>(res_img.cols) - 2.0f,
        h = static_cast<float>(res_img.rows) - 2.0f;
    if( x >= 2.0f && y >= 2.0f && x < w && y < h )
      res_vec[i] =  bicubicInterp<T>(res_img, x, y );
    else
      res_vec[i] =  OUT_OF_IMG_VAL;
  }

  return res_vec;
}
