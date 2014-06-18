#include "cv_ext/image_statistics.h"

#include <iostream>
#include <stdexcept>
#include <cmath>

#include "cv_ext/interpolations.h"
#include "cv_ext/debug_tools.h"

using namespace cv_ext;

ImageStatistics :: ImageStatistics( const cv::Mat &img )
: OUT_OF_IMAGE_VALUE(0.0f)
{
  if( img.depth() != cv::DataType<uchar>::type || !img.rows || !img.cols ||
      ( img.channels() != 3 && img.channels() != 1 ) )
    throw std::invalid_argument("Unsopported image");
  
  setImage( img );
}

void ImageStatistics :: setImage( const cv::Mat& img )
{
  if( img.channels() == 3 )
    cv::cvtColor( img, gl_img_, cv::COLOR_RGB2GRAY);
  else
    gl_img_ = img.clone();
}

void ImageStatistics :: computeBlurredImage()
{
  //cv::boxFilter(gl_img_, blured_img_, -1, cv::Size(3,3));
  cv::GaussianBlur(gl_img_, blured_img_, cv::Size(0,0), 1.0);  
}

void ImageStatistics :: computeGradientImages()
{
  //cv::Sobel(_gl_img, dx_img, cv::DataType<float>::type, 1, 0, 3);
  //cv::Sobel(_gl_img, dy_img, cv::DataType<float>::type, 0, 1, 3); 
  cv::Scharr(gl_img_, dx_img_, cv::DataType<float>::type, 1, 0);
  cv::Scharr(gl_img_, dy_img_, cv::DataType<float>::type, 0, 1);  
}

void ImageStatistics :: computeEigenMagnitude()
{
  if( blured_img_.empty() )
    computeBlurredImage();
  
  // Compute Eigenvalues and Eigenvectors
  // TODO Optimize here
  cv::cornerEigenValsAndVecs(blured_img_, eigen_img_, 3, 3);
  
  cv::Mat lamda1_mat( gl_img_.rows, gl_img_.cols, cv::DataType<float>::type ),
      lamda2_mat( gl_img_.rows, gl_img_.cols, cv::DataType<float>::type );
  
  cv::Mat out[] = { lamda1_mat, lamda2_mat };
  int from_to[] = { 0,0, 1,1 };
  cv::mixChannels( &eigen_img_, 1, out, 2, from_to, 2 );
  
  // Compute Eigenvalues magnitude
  cv::magnitude(lamda1_mat, lamda2_mat, eigen_mag_img_);
  cv::normalize(eigen_mag_img_, eigen_mag_img_, 
                1e-8, 1.0, cv::NORM_MINMAX);  
  
  // cv_debug::showDebugImage( eigen_mag_img_, "Eigen magnitudes img" );
}

void ImageStatistics :: computeGradientDirections()
{
  if( dx_img_.empty() || dy_img_.empty() )
    computeGradientImages();

  // Compute the gradient directions image
  cv::Mat gradient_dir_img;
      
  cv::phase(dx_img_, dy_img_, gradient_dir_img);
  
  cv::Mat greater_pi, lower_m_pi;
  gradient_dir_img -= M_PI;
  cv::Mat(gradient_dir_img >= M_PI/2).convertTo(greater_pi, cv::DataType<float>::type, -M_PI/255.0);
  cv::Mat(gradient_dir_img < -M_PI/2).convertTo(lower_m_pi, cv::DataType<float>::type, M_PI/255.0);
  
  gradient_dir_img += greater_pi + lower_m_pi;
  cv::normalize(gradient_dir_img, gradient_dir_img_, 0, 255, cv::NORM_MINMAX, cv::DataType<uchar>::type);

  // cv_debug::showDebugImage( gradient_dir_img_, "Gradient directions img" );
  
}

void ImageStatistics :: computeGradientMagnitude()
{
  if( dx_img_.empty() || dy_img_.empty() )
    computeGradientImages();
  
  cv::Mat gradient_mag_img, abs_dx_img, abs_dy_img;
  
  // Compute the gradient magnitude image
  abs_dx_img = cv::abs(dx_img_);
  abs_dy_img = cv::abs(dy_img_);
  gradient_mag_img = abs_dx_img + abs_dy_img;
  
  // WARNING
  //cv::pow(gradient_mag_img,1.5,gradient_mag_img);
  cv::normalize(gradient_mag_img, gradient_mag_img_, 0, 255, cv::NORM_MINMAX, cv::DataType<uchar>::type);
  
  // cv_debug::showDebugImage( gradient_mag_img_, "Gradient magnitudes img" );  
}

const cv::Mat & ImageStatistics :: getIntensitiesImage()
{
  return gl_img_;
}

const cv::Mat & ImageStatistics :: getBlurredImage()
{
  if( blured_img_.empty() )
    computeBlurredImage();
  return blured_img_;
}

const cv::Mat & ImageStatistics :: getGradientDirectionsImage()
{
  if( gradient_dir_img_.empty() )
    computeGradientDirections();
  
  return gradient_dir_img_;
}

const cv::Mat & ImageStatistics :: getGradientMagnitudesImage()
{
  if( gradient_mag_img_.empty() )
    computeGradientMagnitude();
  
  return gradient_mag_img_;
}

const cv::Mat & ImageStatistics :: getEigenMagnitudesImage()
{
  if( eigen_mag_img_.empty() )
    computeEigenMagnitude();
  
  return eigen_mag_img_;
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getIntensities( const cv::Mat &img_mask )
{
  return getStatisticsFromMask<uchar>( gl_img_, img_mask );
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getBlurredIntensities( const cv::Mat &img_mask )
{
  if( blured_img_.empty() )
    computeBlurredImage();
  return getStatisticsFromMask<uchar>( blured_img_, img_mask );
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getGradientDirections( const cv::Mat &img_mask )
{
  if( gradient_dir_img_.empty() )
    computeGradientDirections();
  
  return getStatisticsFromMask<uchar>( gradient_dir_img_, img_mask );
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getGradientMagnitudes( const cv::Mat &img_mask )
{
  if( gradient_mag_img_.empty() )
    computeGradientMagnitude();
  
  return getStatisticsFromMask<uchar>( gradient_mag_img_, img_mask );
}
  
boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getEigenMagnitudes( const cv::Mat &img_mask )
{
  if( eigen_mag_img_.empty() )
    computeEigenMagnitude();
  
  return getStatisticsFromMask<float>( eigen_mag_img_, img_mask );
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getIntensities( const std::vector<cv::Point2f> &coords, 
                                     Interpolation type )
{
  if( type == NEAREST_NEIGHBOR )
    return getStatisticsFromCordsNN<uchar>( gl_img_, coords ); 
  else if( type == BILINEAR )
    return getStatisticsFromCordsBL<uchar>( gl_img_, coords ); 
  else if( type == BICUBIC )
    return getStatisticsFromCordsBC<uchar>( gl_img_, coords ); 
  else
    throw std::invalid_argument("Unknown interpolation type");
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getBlurredIntensities( const std::vector<cv::Point2f> &coords, 
                                            Interpolation type )
{  
  if( blured_img_.empty() )
    computeBlurredImage();
  
  if( type == NEAREST_NEIGHBOR )
    return getStatisticsFromCordsNN<uchar>( blured_img_, coords ); 
  else if( type == BILINEAR )
    return getStatisticsFromCordsBL<uchar>( blured_img_, coords ); 
  else if( type == BICUBIC )
    return getStatisticsFromCordsBC<uchar>( blured_img_, coords ); 
  else
    throw std::invalid_argument("Unknown interpolation type");
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getGradientDirections( const std::vector<cv::Point2f> &coords, 
                                            Interpolation type )
{
  if( gradient_dir_img_.empty() )
    computeGradientDirections();
  
  if( type == NEAREST_NEIGHBOR )
    return getStatisticsFromCordsNN<uchar>( gradient_dir_img_, coords ); 
  else if( type == BILINEAR )
    return getStatisticsFromCordsBL<uchar>( gradient_dir_img_, coords ); 
  else if( type == BICUBIC )
    return getStatisticsFromCordsBC<uchar>( gradient_dir_img_, coords ); 
  else
    throw std::invalid_argument("Unknown interpolation type");
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getGradientMagnitudes( const std::vector<cv::Point2f> &coords, 
                                            Interpolation type )
{
  if( gradient_mag_img_.empty() )
    computeGradientMagnitude();
  
  if( type == NEAREST_NEIGHBOR )
    return getStatisticsFromCordsNN<uchar>( gradient_mag_img_, coords ); 
  else if( type == BILINEAR )
    return getStatisticsFromCordsBL<uchar>( gradient_mag_img_, coords ); 
  else if( type == BICUBIC )
    return getStatisticsFromCordsBC<uchar>( gradient_mag_img_, coords ); 
  else
    throw std::invalid_argument("Unknown interpolation type");
}

boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getEigenMagnitudes( const std::vector<cv::Point2f> &coords, 
                                         Interpolation type )
{
  if( eigen_mag_img_.empty() )
    computeEigenMagnitude();
  
  if( type == NEAREST_NEIGHBOR )
    return getStatisticsFromCordsNN<float>( eigen_mag_img_, coords ); 
  else if( type == BILINEAR )
    return getStatisticsFromCordsBL<float>( eigen_mag_img_, coords ); 
  else if( type == BICUBIC )
    return getStatisticsFromCordsBC<float>( eigen_mag_img_, coords ); 
  else
    throw std::invalid_argument("Unknown interpolation type");
}
    
template <typename T> boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getStatisticsFromMask( const cv::Mat &stats_img, 
                                            const cv::Mat &img_mask ) const
{
  if( !img_mask.empty() &&
      (img_mask.depth() != cv::DataType<uchar>::type || img_mask.channels() != 1 ||
       img_mask.rows != stats_img.rows || 
       img_mask.cols != stats_img.cols) )
    throw std::invalid_argument("Invalid image mask");
  
  boost::shared_ptr< std::vector<float> > stats_vec_ptr( new std::vector<float> );
  std::vector<float> &stats_vec = *(stats_vec_ptr.get());
  stats_vec.resize( stats_img.total() );
  
  int i_pt = 0;
  if( img_mask.empty() )
  {
    for (int y = 0; y < stats_img.rows; y++)
    {
      const T *stats = stats_img.ptr<T>(y);
      for (int x = 0; x < stats_img.cols; x++, stats++)
        stats_vec[i_pt++] = float(*stats);
    }
  }
  else
  {
    for (int y = 0; y < stats_img.rows; y++)
    {
      const T *stats = stats_img.ptr<T>(y);
      const uchar *masks = img_mask.ptr<uchar>(y);
      for (int x = 0; x < stats_img.cols; x++, stats++, masks++)
        if(*masks)
          stats_vec[i_pt++] = float(*stats);
    }
  }
  stats_vec.resize(i_pt);
  
  return stats_vec_ptr;
}

template <typename T> boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getStatisticsFromCordsNN( const cv::Mat &stats_img, 
                                               const std::vector<cv::Point2f> &coords ) const
{
  boost::shared_ptr< std::vector<float> > stats_vec_ptr( new std::vector<float>);
  std::vector<float> &stats_vec = *(stats_vec_ptr.get());
  int v_size = coords.size();
  stats_vec.resize( v_size );
  int w = stats_img.cols, h = stats_img.rows;
  
  for( int i = 0; i < v_size; i++ )
  {
    const cv::Point2f coord = coords.at(i);
    int x = round(coord.x), y = round(coord.y);
    if( x >= 0 && y >= 0 && x < w && y < h )
      stats_vec[i] = float( stats_img.at<T> ( y, x ) );
    else
      stats_vec[i] = OUT_OF_IMAGE_VALUE;
  }
  
  return stats_vec_ptr;
}

template <typename T> boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getStatisticsFromCordsBL( const cv::Mat &stats_img, 
                                               const std::vector<cv::Point2f> &coords ) const
{
  boost::shared_ptr< std::vector<float> > stats_vec_ptr( new std::vector<float>);
  std::vector<float> &stats_vec = *(stats_vec_ptr.get());
  int v_size = coords.size();
  stats_vec.resize( v_size );
  float w = float(stats_img.cols), h = float(stats_img.rows);
  
  for( int i = 0; i < v_size; i++ )
  {
    const cv::Point2f coord = coords.at(i);
    float x = coord.x, y = coord.y;
    if( x >= 1.0f && y >= 1.0f && x < w - 1.0f && y < h - 1.0f )
      stats_vec[i] =  bilinearInterp<T>( stats_img, x, y );
    else
      stats_vec[i] = OUT_OF_IMAGE_VALUE;
  }
  
  return stats_vec_ptr;
}

template <typename T> boost::shared_ptr< std::vector<float> > 
  ImageStatistics :: getStatisticsFromCordsBC( const cv::Mat &stats_img, 
                                               const std::vector<cv::Point2f> &coords ) const
{
  boost::shared_ptr< std::vector<float> > stats_vec_ptr( new std::vector<float>);
  std::vector<float> &stats_vec = *(stats_vec_ptr.get());
  int v_size = coords.size();
  stats_vec.resize( v_size );
  float w = float(stats_img.cols), h = float(stats_img.rows);
  
  for( int i = 0; i < v_size; i++ )
  {
    const cv::Point2f coord = coords.at(i);
    float x = coord.x, y = coord.y;
    if( x >= 2.0f && y >= 2.0f && x < w - 2.0f && y < h - 2.0f )
      stats_vec[i] =  bicubicInterp<T>( stats_img, x, y );
    else
      stats_vec[i] = OUT_OF_IMAGE_VALUE;
  }
  
  return stats_vec_ptr;
}