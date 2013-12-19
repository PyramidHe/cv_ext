#ifndef IMAGESTATISTICS_H
#define IMAGESTATISTICS_H

#include <boost/shared_ptr.hpp>
#include <vector>
#include <opencv2/opencv.hpp>

class ImageStatistics
{
public:
  
  static boost::shared_ptr< ImageStatistics > createImageStatistics( const cv::Mat &img )
  {
    return boost::shared_ptr< ImageStatistics > ( new ImageStatistics ( img ) );
  };
  
  virtual ~ImageStatistics(){};
  
  enum Interpolation{ NEAREST_NEIGHBOR, BILINEAR };
  
  boost::shared_ptr< std::vector<float> > 
    getIntensities( const cv::Mat &img_mask = cv::Mat() ) const;
  boost::shared_ptr< std::vector<float> > 
    getGradientDirections( const cv::Mat &img_mask = cv::Mat() ) const;
  boost::shared_ptr< std::vector<float> > 
    getGradientMagnitudes( const cv::Mat &img_mask = cv::Mat() ) const;
  boost::shared_ptr< std::vector<float> > 
    getEigenMagnitudes( const cv::Mat &img_mask = cv::Mat() ) const;
  
  boost::shared_ptr< std::vector<float> > 
    getIntensities( const std::vector<cv::Point2f> &coords, 
                    Interpolation type = BILINEAR ) const;
  boost::shared_ptr< std::vector<float> > 
    getGradientDirections( const std::vector<cv::Point2f> &coords, 
                           Interpolation type = BILINEAR  ) const;
  boost::shared_ptr< std::vector<float> > 
    getGradientMagnitudes( const std::vector<cv::Point2f> &coords, 
                           Interpolation type = BILINEAR  ) const;
  boost::shared_ptr< std::vector<float> > 
    getEigenMagnitudes( const std::vector<cv::Point2f> &coords, 
                        Interpolation type = BILINEAR  ) const;
  
  const float OUT_OF_IMAGE_VALUE;
    
private:
  
  ImageStatistics( const cv::Mat &img );
  
  void setImage( const cv::Mat &img );
  void computeEigenStats();
  void computeGradientStats();
  
  template <typename T> boost::shared_ptr< std::vector<float> > 
    getStatisticsFromMask( const cv::Mat &stats_img, const cv::Mat &img_mask ) const;
  template <typename T> boost::shared_ptr< std::vector<float> > 
   getStatisticsFromCordsNN( const cv::Mat &stats_img, 
                             const std::vector<cv::Point2f> &coords ) const;
  template <typename T> boost::shared_ptr< std::vector<float> > 
   getStatisticsFromCordsBL( const cv::Mat &stats_img, 
                             const std::vector<cv::Point2f> &coords ) const;
                                               
  cv::Mat gl_img_;
  cv::Mat blured_img_;
  cv::Mat eigen_img_;
  cv::Mat eigen_mag_img_;
  cv::Mat gradient_dir_img_;
  cv::Mat gradient_mag_img_;
  
};

#endif // IMAGESTATISTICS_H
