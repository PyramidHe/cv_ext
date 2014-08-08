#pragma once

#include <vector>
#include <utility>

#include <opencv2/opencv.hpp>   

namespace cv_ext
{

template <typename _T> class HDR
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
  void enableParallelism( bool enable ){ parallelism_enabled_ = enable; };
  
  /**
   * @brief Return true is the algorithms are run in a parallel region
   */
  bool isParallelismEnabled() const { return parallelism_enabled_; };
  
  void setResponses( const std::vector<double> &responses );
  void setWeights( const std::vector<double> &weights );

  void mergeSimple ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times, 
                      cv::Mat &hdr_img );
  void mergeDebevec ( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times, 
                      cv::Mat &hdr_img );
  void tonemapGamma( const cv::Mat &hdr_img, cv::Mat &ldr_img, double gamma = 4.0 );

private:
  
  
  void computeTriangleWeights();
  void computeGaussianWeights();
  
  void computeLinearResponse();
  
  void checkMergerData( const std::vector<cv::Mat> &imgs, const std::vector<float> &exp_times );
  void checkTonemapData( const cv::Mat &hdr_img, cv::Mat &ldr_img, double gamma );
  
  bool parallelism_enabled_;
  
  int pix_levels_;
  std::vector<double> responses_, weights_;

};

}