#include <iostream>
#include <vector>
#include <cmath>
#include <climits>
#include <opencv2/opencv.hpp>

#include "cv_ext/debug_tools.h"
#include "drawing_functions.h"

extern "C"
{
#include "lsd.h"
}


using namespace cv;


void extractPointsWithNormals(std::vector< Vec4d > &segments, std::vector<cv::Point2f> &pts, 
                              std::vector<float> &normals )
{
  double m, xc, yc;
  int seg_size = segments.size();
  pts.resize(seg_size);
  normals.resize(seg_size);
  
  for(int i = 0; i < seg_size; i++)
  {
    
    double &x1 = segments[i][0], &y1 = segments[i][1],
           &x2 = segments[i][2], &y2 = segments[i][3];
    
    // center of the line
    pts[i] = cv::Point2f((x1+x2)/2, (y1+y2)/2);

    // Normal direction
    double cos_ang = x2-x1, sin_ang = y2-y1;
    if( sin_ang )
      m = -atan(cos_ang/sin_ang);
    else
      m = -M_PI/2;

    normals[i] = m;
  }
}

int main(int argc, char** argv)
{
  Mat src_img = imread(argv[1], cv::IMREAD_GRAYSCALE), scaled_img;
  
  // Scale image (0.5)
  pyrDown(src_img, scaled_img);

  Mat segments_img = cv::Mat(scaled_img.size(), cv::DataType<cv::Vec3b>::type);
  cv::cvtColor(scaled_img, segments_img, cv::COLOR_GRAY2BGR);

#define OPENCV_LSD
#ifndef OPENCV_LSD
  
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
  delete dbl_segments;
  
#else
  cv::Ptr<LineSegmentDetector> lsd_ptr = createLineSegmentDetector( LSD_REFINE_STD /*_refine*/, 
                                                                    1.0 /*scale*/, 
                                                                    1.0 /*sigma_scale*/, 
                                                                    0.5 /* quant*/,
                                                                    22.5 /* ang_th */, 
                                                                    0.0 /* log_eps */, 
                                                                    0.5 /* density_th */,
                                                                    1024 /* n_bins */);
  
  std::vector< Vec4d > segments;
  lsd_ptr->detect(scaled_img, segments);

#endif
 

  std::vector<cv::Point2f> pts;
  std::vector<float> normals;
  
  extractPointsWithNormals(segments, pts, normals );
  drawSegments< cv::Vec4d >(segments_img, segments );
  drawPointsWithNormals< cv::Point2f, float >(segments_img, pts, normals );

  cv_ext::showDebugImage(segments_img, "Segments");

  return 0;
}