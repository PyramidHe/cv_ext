#ifndef CV_DEBUG_H
#define CV_DEBUG_H

#include <opencv2/opencv.hpp>
namespace cv_debug
{
  void showDebugImage( cv::Mat &img, std::string win_name, bool normalize = true, int sleep = 0 );
}
#endif // CV_DEBUG_H
