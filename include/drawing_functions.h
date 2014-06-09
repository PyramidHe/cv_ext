#ifndef DRAWING_FUNCTIONS_H
#define DRAWING_FUNCTIONS_H

#include <opencv2/opencv.hpp>

template <typename TVec4_> void drawSegments( cv::Mat &img, std::vector< TVec4_ > &segments,
                                              const cv::Scalar color = CV_RGB( 255,0,255 ), 
                                              int tickness = 2)
{
  cv::Point2i pt1, pt2;
  int seg_size = segments.size();

  for(int i = 0; i < seg_size; i++)
  {
    TVec4_ &s = segments[i];
    pt1 = cv::Point2i(round(s[0]),round(s[1]));
    pt2 = cv::Point2i(round(s[2]),round(s[3]));

    if(img.channels() == 3)
    {
      cv::line(img, pt1, pt2, color, tickness);
    }
    else
      cv::line(img, pt1, pt2, color, tickness);
  }
}

template < typename TPoint2_ > void drawPoints(cv::Mat &img, const std::vector< TPoint2_ > &pts )
{
  int pts_size = pts.size(), width = img.cols, height = img.rows;
  for(int i = 0; i< pts_size; i++)
  {
    const float &xc = pts[i].x, &yc = pts[i].y;
    
    if( xc >= 0 && yc >= 0 && xc <= width - 1 && yc <= height - 1)
      img.at<cv::Vec3b>(round(yc),round(xc)) = cv::Vec3b(0, 0, 255);
  }
}

template < typename TPoint2_, typename Tp_ > void drawPointsWithNormals(cv::Mat &img, const std::vector< TPoint2_ > &pts, 
                                                                        const std::vector< Tp_ > &normals, int length = 10 )
{
  float m, dx,dy;
  cv::Point p1, p2;
  int pts_size = pts.size(), width = img.cols, height = img.rows;
  for(int i = 0; i< pts_size; i++)
  {
    const float &xc = pts[i].x, &yc = pts[i].y;
    
    dx = length*cos(normals[i]);
    dy = length*sin(normals[i]);
    
    p1.x = round(xc-dx/2);
    p1.y = round(yc-dy/2);
    p2.x = round(xc+dx/2);
    p2.y = round(yc+dy/2);

    if( p1.x >= 0 && p1.y >= 0 && p2.x >= 0 && p2.y >= 0 &&
        p1.x < width && p1.y < height && p2.x < width && p2.y < height )
    {
  
      cv::line(img, p1, p2, cv::Scalar(0,255,0), 1, 8, 0);
      img.at<cv::Vec3b>(round(yc),round(xc)) = cv::Vec3b(255,255,255);
    }
  }
}


#endif // DRAWING_FUNCTIONS_H