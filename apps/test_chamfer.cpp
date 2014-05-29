#include <iostream>
#include <vector>
#include <cmath>
#include <climits>
#include <opencv2/opencv.hpp>

#include "debug_tools.h"
#include "simple_timer.h"
#include "drawing_functions.h"

extern "C"
{
#include "lsd.h"
}

int main(int argc, char** argv)
{
  cv::Mat src_img = imread(argv[1], cv::IMREAD_GRAYSCALE), scaled_img;
  
  // Scale image (0.5)
  cv::pyrDown(src_img, scaled_img);

  cv::Mat seg_img = cv::Mat(scaled_img.size(), cv::DataType<uchar>::type, cv::Scalar(255)),
      dist_img = cv::Mat(scaled_img.size(), cv::DataType<float>::type);

  double *dbl_img = new double[scaled_img.cols*scaled_img.rows];

  for(int y = 0; y < scaled_img.rows; y++)
    for(int x=0; x < scaled_img.cols; x++)
      dbl_img[ x + y * scaled_img.cols ] = (double)scaled_img.at<uchar>(y,x);

  int n_segments;
  
  // double *dbl_segments = lsd(&n_segments, dbl_img, scaled_img.cols, scaled_img.rows);
  
  double *dbl_segments = LineSegmentDetection( &n_segments, dbl_img, scaled_img.cols, scaled_img.rows,
                                                1.0 /*scale*/, 
                                                1.0 /*sigma_scale*/, 
                                                0.5 /* quant*/,
                                                22.5 /* ang_th */, 
                                                0.0 /* log_eps */, 
                                                0.5 /* density_th */,
                                                1024 /* n_bins */,
                                                NULL, NULL, NULL );

  delete [] dbl_img;  
  std::vector< cv::Vec4d > segments;
  segments.resize(n_segments);

  for(int i = 0; i < n_segments; i++)
  {
    cv::Vec4d &s = segments[i];
    s[0] = dbl_segments[7*i];
    s[1] = dbl_segments[7*i + 1];
    s[2] = dbl_segments[7*i + 2];
    s[3] = dbl_segments[7*i + 3];
  }
  delete dbl_segments;
  

  std::vector<cv::Point2f> pts;
  std::vector<float> normals;
  
  drawSegments< cv::Vec4d >(seg_img, segments, cv::Scalar(0) );
  cv_ext::SimpleTimer timer;
  timer.reset();
  cv::distanceTransform(seg_img, dist_img, cv::DIST_L2, cv::DIST_MASK_PRECISE );
  //cv::distanceTransform(seg_img, dist_img, cv::DIST_L2, 3);
  std::cout<<"Dist transform "<<timer.elapsedTimeMs()<<std::endl;
  //cv_ext::showDebugImage(seg_img, "Segments");
  cv_ext::showDebugImage(dist_img, "Dist");

  return 0;
}