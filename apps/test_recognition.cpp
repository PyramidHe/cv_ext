#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include "opencv2/imgproc/imgproc.hpp"

#include "debug_tools.h"

extern "C"
{
#include "lsd.h"
}

#ifndef CV_GRAY2BGR
#define CV_GRAY2BGR 8
#endif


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
      cv::line(img, pt1, pt2, CV_RGB( 255,0,255 ), 2);
    }
    else
      cv::line(img, pt1, pt2, CV_RGB( 255,255,255 ), 2);
  }
}

// TODO
// void extractPointsWithNormals(std::vector< Vec4d > &segments, std::vector< Vec3d > &pwn )
// {
//  ...
// }

// void drawPointsWithNormals(Mat &img, std::vector< Vec3d > &pwn )
// {
//  ...
// }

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

  // TODO
//   std::vector< Vec3d > pwn;
//   extractPointsWithNormals(segments, pwn );
//   drawPointsWithNormals(segments_img, pwn );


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


