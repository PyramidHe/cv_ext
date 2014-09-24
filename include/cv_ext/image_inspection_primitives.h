#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdlib>
#include <algorithm>

namespace cv_ext
{
/**
* @brief Provides a vector of the points that belong to a line segment 
*        connecting two points. The line is computed using the
*        bresenham algorithm, with tickness = 1

* @param[in] p0 Line segment start point
* @param[in] p1 Line segment end point
* @param[out] line_pts Output line points
*/  
void getLinePoints( const cv::Point &p0, const cv::Point &p1, std::vector<cv::Point> &line_pts );
}
