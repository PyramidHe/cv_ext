#include <stdexcept>
#include <algorithm> 
#include <limits>

#include <omp.h>

#include "cv_ext/hdr.h"

using namespace cv_ext;

template <typename _T> HDR<_T>::HDR() :
  parallelism_enabled_(false) 
{
  pix_levels_ = std::numeric_limits<_T>::max() + 1;
  
  computeGaussianWeights();
  computeLinearResponse();
}

template <typename _T> void HDR<_T>::setResponses( const std::vector<double> &responses )
{
  if( responses.size() != pix_levels_ || weights_.size() != pix_levels_ )
      throw std::invalid_argument("Wrong responses size (it must be equal to \
                                  the number of possible pixel values)"); 
      
  responses_ = responses;
}

template <typename _T> void HDR<_T>::setWeights( const std::vector<double> &weights )
{
  if ( weights.size() != pix_levels_ )
      throw std::invalid_argument("Wrong weights size (it must be equal to \
                                   the number of possible pixel values)"); 
      
  weights_ = weights;
}

    
template <typename _T> 
void HDR<_T>::mergeDebevec ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times, 
                             cv::Mat &hdr_img )
{
  checkMergerData( imgs, exp_times );
  
  const int n_images = imgs.size();
  const int width = imgs[0].cols, height  = imgs[0].rows;
  hdr_img = cv::Mat( cv::Size(width, height), cv::DataType<float>::type );
    
  // Compute natural logarithm of exposure times 
  std::vector < double > ln_exp_times( exp_times.size() );
  for( int i = 0; i < n_images; i++)
    ln_exp_times[i] = log(exp_times[i]);
  
  // Compute natural logarithm of responses
  std::vector<double> ln_responses(pix_levels_);
  for( int i = 0; i < pix_levels_; i++)
    ln_responses[i] = log(responses_[i]);
  
  #pragma omp parallel for if( parallelism_enabled_ )
  for ( int y = 0; y < height; y++ )
  {
    float *hdr_p = hdr_img.ptr<float> ( y );
    std::vector< _T *> imgs_p(n_images);
    
    for ( int i = 0; i < n_images; i++ )
      imgs_p[i] = (_T *)imgs[i].ptr<_T> ( y );
    
    for ( int x = 0; x < width; x++, hdr_p++ )
    {
      double hdr_val = 0, eta = 0.0;
      
      // For all the exposures
      for( int i = 0; i < n_images; i++)
      {
        double ln_exp_time = ln_exp_times[i];
        _T ldr_val = *imgs_p[i]++;
        
        hdr_val += weights_[ldr_val] * ( ln_responses[ldr_val] - ln_exp_time );
        eta += weights_[ldr_val];
      }
      
      if( eta )
        hdr_val *= (1.0/eta);
      else
        hdr_val = 0;
      
      *hdr_p = float(exp(hdr_val));
    }
  }
}


template <typename _T> 
  void HDR<_T>::tonemapGamma( const cv::Mat &hdr_img, cv::Mat &ldr_img, double gamma )
{
  checkTonemapData( hdr_img, ldr_img, gamma );
  
  ldr_img = cv::Mat(hdr_img.size(), cv::DataType< float >::type);    
  const int pix_levels = std::numeric_limits<_T>::max() + 1;

  double min, max, range, g = 1.0f / gamma;
  
  cv::minMaxLoc(hdr_img, &min, &max);
  range = max - min;
  
  if( range > DBL_EPSILON) 
    ldr_img = (hdr_img - min) / range;
  else 
    hdr_img.copyTo(ldr_img);
  
  cv::pow(ldr_img, g, ldr_img);
  
  ldr_img *= pix_levels_;
}
  
template <typename _T> void HDR<_T>::computeTriangleWeights()
{
  weights_.resize(pix_levels_);
  int h = pix_levels_ / 2;
  
  double s = 0.0;
  
  for(int i = 0; i < h; i++)
    s += ( weights_[i] = double(i + 1) );
  
  for(int i = h; i < pix_levels_; i++) 
    s += ( weights_[i] = double( pix_levels_ - i) );
  
  s = 1.0/s;
  
  for(int i = 0; i < pix_levels_; i++)
    weights_[i] *= s;
}

template <typename _T> void HDR<_T>::computeGaussianWeights()
{
  weights_.resize(pix_levels_);
  int h = pix_levels_ / 2;
  double sigma = double(h);
  
  double s = 0.;
  for (int x = -h, i = 0; i < pix_levels_; x++, i++)
    s += ( weights_[i] = exp(-double(x*x)/(2.0*sigma*sigma)) );
  
  s = 1./s;
  for (int i = 0; i < pix_levels_; i++)
    weights_[i] *= s;
}

template <typename _T> void HDR<_T>::computeLinearResponse()
{
  responses_.resize( pix_levels_ );
  
  for( int i = 0; i < pix_levels_; i++ )
    responses_[i] = double(i + 1);
}


template <typename _T> 
  void HDR<_T>::checkMergerData ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times )
{
  if( imgs.size() < 3 || imgs.size() != exp_times.size() )
    throw std::invalid_argument("Input images vector and exposure times vector should have same size >= 3");

  if( imgs[0].channels() != 1 || imgs[0].type() != cv::DataType<_T>::type )
    throw std::invalid_argument("Unsupported image: only single channel images are supported and with same \
                                type as the one in the template paramater (uchar or ushort)");
  
  for ( int i = 0 ; i < imgs.size() ; i++ )
  {
    if( imgs[i].size() != imgs[0].size() || imgs[i].type() != imgs[0].type() || exp_times[i] <= 0 )
      throw std::invalid_argument("Input images should have the same type an size and the exposure \
                                  times should be greater than zero");
  }
}

template <typename _T> 
  void HDR<_T>::checkTonemapData( const cv::Mat &hdr_img, cv::Mat &ldr_img, double gamma )
{
  if( !hdr_img.rows || !hdr_img.cols || hdr_img.channels() != 1 || 
      hdr_img.type() != cv::DataType< float >::type )
    throw std::invalid_argument("Unsupported image: size must be greater than zero and \
                                only single channel, float images are supported ");
}
  
// Only uchar and ushort data type supported
template class HDR<uchar>;
template class HDR<ushort>;