#pragma once

#include <vector>

#include <opencv2/opencv.hpp>
#include "cv_ext/types.h"

namespace cv_ext
{

template < typename _TPixDepth > class HDR
{

public:

  HDR();
  ~HDR() {};

  /**
   * @brief Enable/disable parallelism for the projected algorithm
   *
   * @param enable If true, algorithms are run in a parallel region,
   *               otherwise it is run as a single thread
   */
  void enableParallelism ( bool enable )
  {
    parallelism_enabled_ = enable;
  };

  /**
   * @brief Return true is the algorithms are run in a parallel region
   */
  bool isParallelismEnabled() const
  {
    return parallelism_enabled_;
  };

  virtual void merge ( const std::vector<cv::Mat> &imgs, cv::Mat &hdr_img ) const = 0;
  virtual void merge ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times,
                       cv::Mat &hdr_img ) const = 0;

protected:

  void computeTriangleWeights( std::vector<double> &weights ) const;
  void computeGaussianWeights( std::vector<double> &weights, double sigma  ) const;
  
  void computeTriangleWeights( std::vector<double> &gl_weights, std::vector<cv::Vec3d> &bgr_weights ) const;
  void computeGaussianWeights( std::vector<double> &gl_weights, std::vector<cv::Vec3d> &bgr_weights, 
                               double sigma  ) const;
  void computeLinearResponse( std::vector<double> &gl_responses, std::vector<cv::Vec3d> &bgr_responses ) const;

  void checkData ( const std::vector<cv::Mat> &imgs ) const;
  void checkData ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times ) const;
  
  bool parallelism_enabled_;
  int pix_levels_;

};

template <typename _TPixDepth> class DevebecHDR : public HDR<_TPixDepth>
{

public:

  DevebecHDR();
  ~DevebecHDR() {};
  
  void setResponses ( const std::vector<double> &responses );
  void setWeights ( const std::vector<double> &weights );
  void setResponses ( const std::vector<cv::Vec3d> &responses );
  void setWeights ( const std::vector<cv::Vec3d> &weights );
  
  void setWeights ( WeightFunctionType type );

  virtual void merge ( const std::vector<cv::Mat> &imgs, cv::Mat &hdr_img ) const;
  virtual void merge ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times,
                       cv::Mat &hdr_img ) const;
  
private:

  void computeLogResponses();
  
  std::vector<double> gl_responses_, ln_gl_responses_, gl_weights_;
  std::vector<cv::Vec3d> bgr_responses_, ln_bgr_responses_, bgr_weights_;
  
};

template <typename _TPixDepth> class MertensHDR : public HDR<_TPixDepth>
{

public:

  MertensHDR();
  ~MertensHDR() {};

  void setExposednessSigma( double sigma );
  double exposednessSigma() const { return exposedness_sigma_; };

  double contrastExponent() const { return contrast_exp_; };
  double saturationExponent() const{ return saturation_exp_; };
  double exposednessExponent() const { return exposedness_exp_; };
  
  void setContrastExponent( double val ) { contrast_exp_ = val; };
  void setSaturationExponent( double val ) { saturation_exp_ = val; };
  void setExposednessExponent( double val ) { exposedness_exp_ = val; };
  
  virtual void merge ( const std::vector<cv::Mat> &imgs, cv::Mat &hdr_img ) const;
  virtual void merge ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times,
                       cv::Mat &hdr_img ) const;
                       
private:
  
  void fillWeightsBorders( std::vector<cv::Mat> &weights, cv::Mat &weights_sum ) const;
  
  double exposedness_sigma_;
  std::vector<double> exposedness_weights_;
  
  double contrast_exp_, saturation_exp_, exposedness_exp_;
};



class Tonemap
{

public:

  Tonemap() : max_level_( 255 ){};
  ~Tonemap() {};

  virtual void compute( const cv::Mat &hdr_img, cv::Mat &ldr_img ) const = 0;

  void setMaxLevel( unsigned int max_level ){ max_level_ = max_level; };  
  unsigned int maxLevel() const { return max_level_; };
  
protected:
  
  void checkData ( const cv::Mat &hdr_img, const cv::Mat &ldr_img ) const;
  unsigned int max_level_;
};

class GammaTonemap : public Tonemap
{

public:

  GammaTonemap() {};
  ~GammaTonemap() {};

  virtual void compute( const cv::Mat &hdr_img, cv::Mat &ldr_img ) const;
  
  void setGamma( double g ) { gamma_ = g; };
  double gamma() const { return gamma_; };
  
private:
  
  double gamma_;
  
};

}