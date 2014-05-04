#include <iostream>
#include <vector>
#include <cmath>
#include <climits>
#include <opencv2/opencv.hpp>

#include "debug_tools.h"

extern "C"
{
#include "lsd.h"
}


using namespace cv;


void drawSegments(Mat &img, std::vector< Vec4d > &segments )
{
  Point2i pt1, pt2;
  int seg_size = segments.size();

  for(int i = 0; i < seg_size; i++)
  {
    Vec4d &s = segments[i];
    pt1 = Point2i(round(s[0]),round(s[1]));
    pt2 = Point2i(round(s[2]),round(s[3]));

    if(img.channels() == 3)
    {
      line(img, pt1, pt2, CV_RGB( 255,0,255 ), 2);
    }
    else
      line(img, pt1, pt2, CV_RGB( 255,255,255 ), 2);
  }
}

void extractPointsWithNormals(std::vector< Vec4d > &segments, std::vector< Vec3d > &pwn )
{
  double m, xc, yc;
  int seg_size = segments.size();
  pwn.resize(seg_size);
  for(int i = 0; i < seg_size; i++)
  {
    
    double &x1 = segments[i][0], &y1 = segments[i][1],
           &x2 = segments[i][2], &y2 = segments[i][3];
    
    /*center of the line*/
    xc = (x1+x2)/2;
    yc = (y1+y2)/2;

    /*Line direction*/
    double cos_ang = x2-x1, sin_ang = y2-y1;
    if( sin_ang )
      m = atan(cos_ang/sin_ang);
    else
      m = M_PI/2;

    pwn[i] = Vec3d(xc,yc,m);
  }
}


void drawPointsWithNormals(Mat &img, std::vector< Vec3d > &pwn, int length=10 )
{
  double m, dx,dy;
  Point p1, p2;
  int pwn_size = pwn.size();  
  for(int i = 0; i< pwn_size; i++)
  {
    double &xc = pwn[i][0], &yc = pwn[i][1];
    
    m=tan(pwn[i][2]);
    dx=(length*2)/sqrt(1+m*m);// length=sqrt(dx^2+dy^2) where dy=tan(alfa)*dx, to get a fix length of normales lines
    dy=m*dx;
    
    p1.x = xc-dx/2;
    p1.y = yc-dy/2;
    p2.x = xc+dx/2;
    p2.y = yc+dy/2;
    
    line(img, p1, p2, Scalar(0,255,0), 1, 8, 0);
  }
}

int main(int argc, char** argv)
{
  Mat src_img = imread(argv[1], CV_LOAD_IMAGE_GRAYSCALE), scaled_img;
  
  // Scale image (0.5)
  pyrDown(src_img, scaled_img);

  Mat segments_img = cv::Mat(scaled_img.size(), cv::DataType<cv::Vec3b>::type);
  cv::cvtColor(scaled_img, segments_img, CV_GRAY2BGR);

  double *dbl_img = new double[scaled_img.cols*scaled_img.rows];

  for(int y = 0; y < scaled_img.rows; y++)
    for(int x=0; x < scaled_img.cols; x++)
      dbl_img[ x + y * scaled_img.cols ] = (double)scaled_img.at<uchar>(y,x);

  int n_segments;
  double *dbl_segments = lsd(&n_segments, dbl_img, scaled_img.cols, scaled_img.rows);

  std::vector< Vec4d > segments;
  segments.resize(n_segments);

  for(int i = 0; i < n_segments; i++)
  {
    Vec4d &s = segments[i];
    s[0] = dbl_segments[7*i];
    s[1] = dbl_segments[7*i + 1];
    s[2] = dbl_segments[7*i + 2];
    s[3] = dbl_segments[7*i + 3];
  }


  drawSegments(segments_img, segments );

  std::vector< Vec3d > pwn;
  extractPointsWithNormals(segments, pwn );
  drawPointsWithNormals(segments_img, pwn );


  cv_ext::showDebugImage(segments_img, "Segments");

  delete [] dbl_img;
  delete dbl_segments;

  return 0;
}

// camera:
//    Intrinsics: !!opencv-matrix
//       rows: 3
//       cols: 3
//       dt: d
//       data: [ 3.7836102046931178e+003, 0., 1.3511979719904882e+003, 0.,
//           3.7897374966115935e+003, 1.0490633089191706e+003, 0., 0., 1. ]
//    Distortion: !!opencv-matrix
//       rows: 1
//       cols: 5
//       dt: d
//       data: [ -1.2443582147768216e-001, 3.2200918758435065e-001,
//           -1.3077331614450378e-003, 2.3675378418680513e-003,
//           -3.8484928781012356e-001 ]
//


