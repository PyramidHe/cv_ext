#ifndef CV_EXT_DEBUG_TOOLS_H
#define CV_EXT_DEBUG_TOOLS_H

#include <opencv2/opencv.hpp>

namespace cv_ext
{
  void showDebugImage( const cv::Mat &img, std::string win_name, bool normalize = true, int sleep = 0 );
  
  cv::Mat drawDenseOptFlow( const cv::Mat &flow, const cv::Mat &img, int step, 
                            const cv::Scalar &color, const cv::Mat &mask = cv::Mat() );
}
#endif // CV_EXT_CV_DEBUG_H
