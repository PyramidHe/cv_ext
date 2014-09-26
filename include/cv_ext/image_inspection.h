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
 * 
 * @param[in] p0 Line segment start point
 * @param[in] p1 Line segment end point
 * @param[out] line_pts Output line points
 */  
void getLinePoints( const cv::Point &p0, const cv::Point &p1, std::vector<cv::Point> &line_pts );

/** 
 * @brief Calculates the integral of a single channel image, along the direction specified in input.
 *        Typenames _Tin and _Tout represent the input and output image pixel depths, respectively 
 *        (e.g., _Tin can be uchar, float, double, ..., see CV_EXT_PIXEL_DEPTH_TYPES in cv_ext/types.h, 
 *               _Tout can be uint32_t, uint64_t, float or double )
 * 
 * @param[in] src_img Input, source image
 * @param[out] int_img Output, integral image
 * @param[in] direction Direction used to compute the interal
 *  
 * \note The integral image is computed following a line computed using the
 * bresenham algorithm, see getLinePoints() function
 */
template < typename _Tin, typename _Tout> 
  void computeIntagralImage( const cv::Mat& src_img, cv::Mat& int_img, double direction = 0 );
  
}
