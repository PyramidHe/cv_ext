#include "cv_ext/image_inspection_primitives.h"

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
