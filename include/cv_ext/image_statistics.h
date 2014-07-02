#pragma once

#include <boost/shared_ptr.hpp>
#include <vector>
#include <opencv2/opencv.hpp>

/* TODO
 * 
 * Optimize Eigenvalues and Eigenvectors computation
 */
namespace cv_ext
{
class ImageStatistics
{
public:
  
  static boost::shared_ptr< ImageStatistics > createImageStatistics( const cv::Mat &img )
  {
    return boost::shared_ptr< ImageStatistics > ( new ImageStatistics ( img ) );
  };
  
  virtual ~ImageStatistics(){};
  
  enum Interpolation{ NEAREST_NEIGHBOR, BILINEAR, BICUBIC };
  
  const cv::Mat &getIntensitiesImage();
  const cv::Mat &getColorsImage();
  const cv::Mat &getBlurredImage();
  const cv::Mat &getGradientDirectionsImage();
  const cv::Mat &getGradientMagnitudesImage();
  const cv::Mat &getEigenMagnitudesImage();
  
  boost::shared_ptr< std::vector<float> > 
    getIntensities( const cv::Mat &img_mask = cv::Mat() );
  boost::shared_ptr< std::vector<float> > 
    getBlurredIntensities( const cv::Mat &img_mask = cv::Mat() );
  boost::shared_ptr< std::vector<float> > 
    getGradientDirections( const cv::Mat &img_mask = cv::Mat() );
  boost::shared_ptr< std::vector<float> > 
    getGradientMagnitudes( const cv::Mat &img_mask = cv::Mat() );
  boost::shared_ptr< std::vector<float> > 
    getEigenMagnitudes( const cv::Mat &img_mask = cv::Mat() );
  
  boost::shared_ptr< std::vector<float> > 
    getIntensities( const std::vector<cv::Point2f> &coords, 
                    Interpolation type = BILINEAR );
  boost::shared_ptr< std::vector<float> > 
    getBlurredIntensities( const std::vector<cv::Point2f> &coords, 
                           Interpolation type = BILINEAR );
  boost::shared_ptr< std::vector<float> > 
    getGradientDirections( const std::vector<cv::Point2f> &coords, 
                           Interpolation type = BILINEAR  );
  boost::shared_ptr< std::vector<float> > 
    getGradientMagnitudes( const std::vector<cv::Point2f> &coords, 
                           Interpolation type = BILINEAR  );
  boost::shared_ptr< std::vector<float> > 
    getEigenMagnitudes( const std::vector<cv::Point2f> &coords, 
                        Interpolation type = BILINEAR  );
  
  const float OUT_OF_IMAGE_VALUE;
    
private:
  
  ImageStatistics( const cv::Mat &img );
  
  void setImage( const cv::Mat &img );
  void computeBlurredImage();
  void computeGradientImages();
  void computeGradientDirections();
  void computeGradientMagnitude();
  void computeEigenMagnitude();
    
  template <typename T> boost::shared_ptr< std::vector<float> > 
    getStatisticsFromMask( const cv::Mat &stats_img, const cv::Mat &img_mask ) const;
  template <typename T> boost::shared_ptr< std::vector<float> > 
   getStatisticsFromCordsNN( const cv::Mat &stats_img, 
                             const std::vector<cv::Point2f> &coords ) const;
  template <typename T> boost::shared_ptr< std::vector<float> > 
   getStatisticsFromCordsBL( const cv::Mat &stats_img, 
                             const std::vector<cv::Point2f> &coords ) const;
  template <typename T> boost::shared_ptr< std::vector<float> > 
   getStatisticsFromCordsBC( const cv::Mat &stats_img, 
                             const std::vector<cv::Point2f> &coords ) const;
                                               
  cv::Mat gl_img_;
  cv::Mat rgb_img_;
  cv::Mat blured_img_;
  cv::Mat dx_img_, dy_img_;
  cv::Mat eigen_img_;
  cv::Mat eigen_mag_img_;
  cv::Mat gradient_dir_img_;
  cv::Mat gradient_mag_img_;
  
};

typedef boost::shared_ptr< ImageStatistics > ImageStatisticsPtr;

}
