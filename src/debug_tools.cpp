#include "cv_ext/debug_tools.h"

#include <stdexcept>

void cv_ext::showDebugImage( const cv::Mat &img, std::string win_name, bool normalize, int sleep )
{
  if( img.channels() == 1 && normalize )
  {
    cv::Mat debug_img;
    cv::normalize(img, debug_img, 0, 255, cv::NORM_MINMAX, cv::DataType<uchar>::type);
    cv::imshow(win_name,debug_img);
  }
  else if( img.channels() == 3 && normalize )
  {
    cv::Mat debug_img;
    cv::normalize(img, debug_img, 0, 255, cv::NORM_MINMAX, cv::DataType<cv::Vec3b>::type);
    cv::imshow(win_name,debug_img);
  }
  else
    cv::imshow(win_name,img);

  if( sleep )
    cv::waitKey(sleep);
  else
    while ( cv::waitKey() != 27);
}

cv::Mat cv_ext::drawDenseOptFlow( const cv::Mat &flow, const cv::Mat &img, int step, 
                                  const cv::Scalar &color, const cv::Mat &mask )
{
  if( flow.depth() != cv::DataType<float>::type || !flow.rows || !flow.cols || flow.channels() != 2 ||
      img.rows != flow.rows || img.cols != flow.cols || img.depth() != cv::DataType<uchar>::type ||
      (img.channels() != 1 && img.channels() != 3) ||
      (!mask.empty() && ( mask.depth() != cv::DataType<uchar>::type || mask.channels() != 1 ||
         mask.rows != flow.rows || mask.cols != flow.cols ) ) )
    throw std::invalid_argument("Unsopported images");
 
  cv::Mat flow_img(flow.rows, flow.cols, cv::DataType< cv::Vec< uchar, 3 > >::type );
  if( img.channels() == 1 )
    cv::cvtColor(img, flow_img, cv::COLOR_GRAY2BGR );
  else
    img.copyTo(flow_img);
  
  if( !mask.empty() )
  {
    for(int y = 0; y < flow_img.rows; y += step)
    {
      const uchar *mask_p = mask.ptr<uchar>(y);
      const cv::Point2f *flow_p = flow.ptr<cv::Point2f>(y);
      
      for(int x = 0; x < flow_img.cols; x += step, mask_p += step, flow_p += step ) 
      {
        if( *mask_p )
        {
          const cv::Point2f &fxy = *flow_p;
          cv::line(flow_img, cv::Point(x,y), 
          cv::Point( cvRound(x + fxy.x), cvRound(y +fxy.y) ), color);
        }
      }
    }
  }
  else
  {
    for(int y = 0; y < flow_img.rows; y += step)
    {
      const cv::Point2f *flow_p = flow.ptr<cv::Point2f>(y);
      
      for(int x = 0; x < flow_img.cols; x += step, flow_p += step ) 
      {
        const cv::Point2f &fxy = *flow_p;
        cv::line(flow_img, cv::Point(x,y), 
                  cv::Point( cvRound(x + fxy.x), cvRound(y +fxy.y) ), color);
      }
    }
  }
  
  return flow_img;
}