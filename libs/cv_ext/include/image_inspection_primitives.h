#ifndef CV_EXT_IMAGE_INSPECTION_PRIMITIVES_H
#define CV_EXT_IMAGE_INSPECTION_PRIMITIVES_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdlib>
#include <algorithm>

namespace cv_ext
{
  void getLinePoints( cv::Point p1, cv::Point p2, std::vector<cv::Point> &line_pts );
}

#endif // CV_EXT_IMAGE_INSPECTION_PRIMITIVES_H
