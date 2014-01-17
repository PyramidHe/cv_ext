#include "cv_debug.h"

#include <stdexcept>

void cv_debug::showDebugImage( const cv::Mat &img, std::string win_name, bool normalize, int sleep )
{
  if( img.channels() == 1 && normalize )
  {
    cv::Mat debug_img;
    cv::normalize(img, debug_img, 0, 255, cv::NORM_MINMAX, cv::DataType<uchar>::type);
    cv::imshow(win_name,debug_img);
  }
  else
    cv::imshow(win_name,img);

  if( sleep )
    cv::waitKey(sleep);
  else
    while ( cv::waitKey() != 27);
}

cv::Mat cv_debug::drawDenseOptFlow( const cv::Mat &flow, const cv::Mat &img, int step, 
                          const cv::Scalar &color, const cv::Mat &mask )
{
  if( flow.depth() != cv::DataType<float>::type || !flow.rows || !flow.cols || flow.channels() != 2 ||
      img.rows != flow.rows || img.cols != flow.cols || img.depth() != cv::DataType<uchar>::type ||
      (img.channels() != 1 && img.channels() != 3) ||
      (! mask.empty() && ( mask.depth() != cv::DataType<uchar>::type || mask.channels() != 1 ) ||
         mask.rows != flow.rows || mask.cols != flow.cols ) )
    throw std::invalid_argument("Unsopported images");
 
  cv::Mat flow_img(flow.rows, flow.cols, cv::DataType< cv::Vec< uchar, 3 > >::type );
  if( img.channels() == 1 )
    cv::cvtColor(img, flow_img, CV_GRAY2BGR );
  else
    img.copyTo(flow_img);
  
  if( !mask.empty() )
  {
    for(int y = 0; y < flow_img.rows; y += step)
    {
      const uchar *p_mask = mask.ptr<uchar>(y);
      const cv::Point2f *p_flow = flow.ptr<cv::Point2f>(y);
      
      for(int x = 0; x < flow_img.cols; x += step, p_mask += step, p_flow += step ) 
      {
        if( *p_mask )
        {
          const cv::Point2f &fxy = *p_flow;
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
      const cv::Point2f *p_flow = flow.ptr<cv::Point2f>(y);
      
      for(int x = 0; x < flow_img.cols; x += step, p_flow += step ) 
      {
        const cv::Point2f &fxy = *p_flow;
        cv::line(flow_img, cv::Point(x,y), 
                  cv::Point( cvRound(x + fxy.x), cvRound(y +fxy.y) ), color);
      }
    }
  }
  
  return flow_img;
}