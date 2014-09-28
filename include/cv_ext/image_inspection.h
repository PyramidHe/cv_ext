#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include <cv_ext/interpolations.h>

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
 * @param[in] direction Direction used to compute the inegral image (it should be [-M_PI/2, M_PI/2), but
 *                      a normalization is performed internally)
 * 
 * \note The integral image is computed following a line computed using the
 * bresenham algorithm, see getLinePoints() function
 */
template < typename _Tin, typename _Tout> 
  void computeIntagralImage( const cv::Mat& src_img, cv::Mat& int_img, double direction = 0 );

class IntegralImage
{
public:
  
  IntegralImage( const cv::Mat& src_img, double direction = 0 );
  
  const cv::Mat &getImg(){ return int_img_; };
  double getDirection() { return direction_; };
  
  template < typename _TVec4 > inline double getLineSum( const _TVec4 &line_segment ) const;  
  template < typename _TPoint2D > inline double getLineSum( const _TPoint2D &p0, 
                                                            const _TPoint2D &p1 ) const;  
  template < typename _T > inline double getLineSum( const _T &p0_x, const _T &p0_y,
                                                     const _T &p1_x, const _T &p1_y ) const;
  
private:
  cv::Mat int_img_;
  int w_, h_;
  double direction_;
  bool x_major_;
  std::vector<int> lut_;
};


/* Some implemenations */

template < typename _TVec4 > inline  double IntegralImage::getLineSum( const _TVec4 &line_segment ) const
{
  return getLineSum( line_segment[0], line_segment[1], line_segment[2], line_segment[3] );
}

template < typename _TPoint2D > inline double IntegralImage::getLineSum( const _TPoint2D &p0, 
                                                                         const _TPoint2D &p1 ) const
{
  return getLineSum( p0.x, p0.y, p1.x, p1.y );
}

template < typename _T > inline double IntegralImage::getLineSum( const _T &p0_x, const _T &p0_y,
                                                                  const _T &p1_x, const _T &p1_y ) const
{
  int len, h_len, odd = 0;
  // WARNING p0_x == p1_x ???
  cv::Point c = cv::Point((p0_x + p1_x)/2, (p0_y + p1_y)/2);
  
  if( x_major_ )
  {
    if( p1_x > p0_x )
      len = round(p1_x - p0_x) + 1;
    else
      len = round(p0_x - p1_x) + 1;
    
    h_len = len / 2;
    if(len%2)
      odd = 1;
    
    cv::Point p0, p1;
    p0.x = c.x - h_len  - odd;  p1.x = c.x + h_len;
    // std::cout<<"x : "<<p0.x<<" "<<p1.x<<std::endl;
    if( p0.x >= 0 && p1.x >= 0 && p0.x < w_ && p1.x < w_ )
    {
      int dy0 = lut_[p0.x] - lut_[c.x] , dy1 = lut_[p1.x] - lut_[c.x];
//       std::cout<<"direction : "<<direction_<<"lut : "<<lut_[p0.x]<<" "<<lut_[p1.x]<<std::endl;
      p0.y = c.y + dy0;
      p1.y = c.y + dy1;
//       std::cout<<"y: "<<p0.y<<" "<<p1.y<<std::endl;
      if( p0.y >= 0 && p1.y >= 0 && p0.y < h_ && p1.y < h_ )
      {
        return cv_ext::getPix<double>(int_img_, p1.x, p1.y) - 
               cv_ext::getPix<double>(int_img_, p0.x, p0.y);         
      }
    }
  }
  else
  {
    if( p1_y > p0_y )
      len = round(p1_y - p0_y) + 1;
    else
      len = round(p0_y - p1_y) + 1;


    h_len = len / 2;
    if(len%2)
      odd = 1;

    cv::Point p0, p1;
    if( direction_ > 0 )
    {
      p0.y = c.y - h_len  - odd;  p1.y = c.y + h_len;
    }
    else
    {
      p0.y = c.y + h_len; p1.y = c.y - h_len  - odd;  
    }
//     std::cout<<"y: "<<p0.y<<" "<<p1.y<<std::endl;
    if( p0.y >= 0 && p1.y >= 0 && p0.y < h_ && p1.y < h_ )
    {
      int dx0 = lut_[p0.y] - lut_[c.y], dx1 = lut_[p1.y] - lut_[c.y];
    if( direction_ > 0 )
    {      
      p0.x = c.x + dx0;
      p1.x = c.x + dx1;
    }
    else
    {
      p0.x = c.x + dx1;
      p1.x = c.x + dx0;      
    }
//       std::cout<<"x : "<<p0.x<<" "<<p1.x<<std::endl;
      std::cout<<"INPUT : "<<p0_x<<" " <<p0_y<<" " <<p1_x<<" " <<p1_y<<std::endl;
      std::cout<<"direction : "<<direction_<<" p0 : "<<p0<<" p1 "<<p1<<std::endl;
      if( p0.x >= 0 && p1.x >= 0 && p0.x < w_ && p1.x < w_ )
      {
        return cv_ext::getPix<double>(int_img_, p1.x, p1.y) - 
               cv_ext::getPix<double>(int_img_, p0.x, p0.y);
      }
    }
  }
  return std::numeric_limits< double >::max();
}

}
