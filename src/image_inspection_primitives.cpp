#include "cv_ext/image_inspection_primitives.h"

void cv_ext :: getLinePoints( cv::Point p1, cv::Point p2, std::vector<cv::Point> &line_pts )
{
  int dx =  std::abs<int>(p1.x-p2.x), sx = p1.x<p2.x ? 1 : -1;
  int dy = -std::abs<int>(p1.y-p2.y), sy = p1.y<p2.y ? 1 : -1;
  int err = dx+dy, e2;
  int line_size = std::max<int>(dx,-dy) + 1;
  
  line_pts.clear();
  line_pts.resize(line_size);
  
  cv::Point p = p1;
  for( int i = 0; i < line_size; i++)
  {
    line_pts[i] = p;
    e2 = 2*err;
    if (e2 >= dy) { err += dy; p.x += sx; } 
    if (e2 <= dx) { err += dx; p.y += sy; }
  }
}
