#include "cv_debug.h"

void cv_debug :: showDebugImage( cv::Mat &img, std::string win_name, bool normalize, int sleep )
{
  if( normalize )
  {
    cv::Mat debug_img;
    cv::normalize(img, debug_img, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::imshow(win_name,debug_img);
  }
  else
    cv::imshow(win_name,img);

  if( sleep )
    cv::waitKey(sleep);
  else
    while ( cv::waitKey() != 27);
}