#ifndef CV_INTERPOLATIONS_H
#define CV_INTERPOLATIONS_H

#include <cmath>
#include <opencv2/opencv.hpp>

/* TODO 
 * 
 * Implement in SSE
*/

static inline float cubicInterp(float offset, float v0,float v1, float v2, float v3)
{
   return   (((( -7.0f * v0 + 21.0f * v1 - 21.0f * v2 + 7.0f * v3 ) * offset +
               ( 15.0f * v0 - 36.0f * v1 + 27.0f * v2 - 6.0f * v3 ) ) * offset +
               ( -9.0f * v0 + 9.0f * v2 ) ) * offset + (v0 + 16.0f * v1 + v2) ) / 18.0f;  
}

namespace cv_interpolations
{
  template <typename T> inline float bilinearInterp ( const cv::Mat &img, float x, float y )
  {
          int x0 = floor ( double ( x ) ), y0 = floor ( double ( y ) );
          int x1 = x0 + 1, y1 = y0 + 1;

          float bilienar_mat[] = { float ( img.at<T> ( y0, x0 ) ), float ( img.at<T> ( y1, x0 ) ),
                                  float ( img.at<T> ( y0, x1 ) ), float ( img.at<T> ( y1, x1 ) )
                                };
          float x_mat[] = { 1.0f- ( x- ( float ) x0 ) , ( x- ( float ) x0 ) };
          float y_mat[] = { 1.0f- ( y- ( float ) y0 ) , ( y- ( float ) y0 ) };

          return x_mat[0]* ( bilienar_mat[0]*y_mat[0] + bilienar_mat[1]*y_mat[1] )
                + x_mat[1]* ( bilienar_mat[2]*y_mat[0] + bilienar_mat[3]*y_mat[1] );
  }

  template <typename T> inline float bicubicInterp ( const cv::Mat &img, float x, float y )
  {
    int x0 = floor ( double ( x ) ), y0 = floor ( double ( y ) );
    float dx = x - x0, dy = y - y0;
    float v[4];
    
    int tx = x0 - 1, ty = y0 - 1;
    for( int i = 0; i < 4; i++)
    {
      
      v[i] = cubicInterp(dx, float ( img.at<T> ( ty, tx ) ),
                             float ( img.at<T> ( ty, tx + 1) ),
                             float ( img.at<T> ( ty, tx + 2) ),
                             float ( img.at<T> ( ty, tx + 3) ) );
      ty++;
    }
    
    return cubicInterp( dy, v[0],v[1],v[2],v[3] );

  }
}

#endif // CVINTERPOLATIONS_H
