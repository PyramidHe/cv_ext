#include "cv_ext/image_inspection_primitives.h"
#include "cv_ext/base.h"
#include "cv_ext/types.h"

void cv_ext :: getLinePoints( const cv::Point &p0, const cv::Point &p1, 
                              std::vector<cv::Point> &line_pts )
{
  int dx =  std::abs<int>(p0.x-p1.x), sx = p0.x<p1.x ? 1 : -1;
  int dy = -std::abs<int>(p0.y-p1.y), sy = p0.y<p1.y ? 1 : -1;
  int err = dx+dy, e2;
  int line_size = std::max<int>(dx,-dy) + 1;
  
  line_pts.clear();
  line_pts.reserve(line_size);
  
  cv::Point p = p0;
  for( int i = 0; i < line_size; i++)
  {
    line_pts.push_back(p);
    e2 = 2*err;
    if (e2 >= dy) { err += dy; p.x += sx; } 
    if (e2 <= dx) { err += dx; p.y += sy; }
  }
}

template < typename _Tin, typename _Tout> 
  void cv_ext::computeIntagralImage( const cv::Mat& src_img, cv::Mat& int_img, double direction )
{
  direction = cv_ext::normalizeAngle(direction);
  if( direction >= M_PI/2 )
    direction -= M_PI;
  else if ( direction < -M_PI/2 )
    direction += M_PI;
  
  int w = src_img.cols, h = src_img.rows;
  int diag_len = ceil(w>h ? sqrt(2*w*w):sqrt(2*h*h));
  cv::Point p0(0, 0), p1(round(double(diag_len)*cos(direction)),
                         round(double(diag_len)*sin(direction)));

  std::vector<cv::Point> line_pts;
  cv_ext::getLinePoints( p0, p1, line_pts );
  _Tout sum = 0;
  
  if( direction >= -M_PI/4 && direction < M_PI/4 )
  { 
    int offset = p1.y - p0.y, init_offset, end_offset;
    if( offset < 0)
    {
      init_offset = 0;
      end_offset = -offset;
    }
    else
    {
      init_offset = -offset;
      end_offset = 0;      
    }
    for(int iy = init_offset; iy < h + end_offset; iy++)
    {
      for( int i = 0; i < line_pts.size(); i++ )
      {
        cv::Point &p = line_pts[i];
        int &x = p.x, y = p.y + iy;
        if( x >= 0 && y >= 0 && x < w && y < h )
        {
          sum += _Tout(src_img.at<_Tin>(y, x));
          int_img.at<_Tout>(y, x) = sum;
        }
      }
    }
  }
  else
  {
    int offset_x = p0.x - p1.x, offset_y = (direction > 0)?0:h;;   
    for(int ix = offset_x; ix < w; ix++)
    {
      for( int i = 0; i < line_pts.size(); i++ )
      {
        cv::Point &p = line_pts[i];
        int x = p.x + ix, y = p.y + offset_y;
        if( x >= 0 && y >= 0 && x < w && y < h )
        {
          sum += _Tout(src_img.at<_Tin>(y, x));
          int_img.at<_Tout>(y, x) = sum;
        }
      }
    }    
  }
}

#define CV_EXT_INSTANTIATE_computeIntagralImage(_T) \
template void cv_ext::computeIntagralImage< _T, uint32_t >( const cv::Mat& src_img, cv::Mat& int_img, double direction ); \
template void cv_ext::computeIntagralImage< _T, uint64_t >( const cv::Mat& src_img, cv::Mat& int_img, double direction ); \
template void cv_ext::computeIntagralImage< _T, float >( const cv::Mat& src_img, cv::Mat& int_img, double direction ); \
template void cv_ext::computeIntagralImage< _T, double >( const cv::Mat& src_img, cv::Mat& int_img, double direction );

CV_EXT_INSTANTIATE( computeIntagralImage, CV_EXT_PIXEL_DEPTH_TYPES );