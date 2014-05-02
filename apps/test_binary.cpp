#include <iostream>
#include <vector>
#include <cmath>
#include <climits>
#include <opencv2/opencv.hpp>
#include "opencv2/core/core.hpp"

#include "debug_tools.h"

using namespace cv;


static void getNormalsNonZero ( Mat &img_gray, std::vector<Point2i> &locations,
                                std::vector< Vec3d > normals )
{

  const double kernel_x[3][3] = {{-1, 0, 1},
                                 {-2, 0, 2},
                                 {-1, 0, 1}};

  const double kernel_y[3][3] = {{-1, -2, -1},
                                 {0,  0,  0},
                                 {1,  2,  1}};

  int size = 0;

  for ( int i=0; i<locations.size(); i++ )
  {
    int &x=locations[i].x , &y=locations[i].y;
    double gx = 0 , gy = 0;
    //Gradients X and Y
    for ( int a = 0; a < 3; a++ )
    {
      int yn = y + a - 1;
      const uchar *pixel = img_gray.ptr<uchar> ( yn );
      for ( int b = 0; b < 3; b++ )
      {
        int xn = x + b - 1;
        gx += pixel[xn] * kernel_x[b][a];
        gy += pixel[xn] * kernel_y[b][a];
      }
    }
    if ( gx != 0 || gy != 0 ) //if both are igual to zero the point is not an edge
    {
      normals[i]=Vec3d ( x,y,atan ( gx/gy ) ); //Nota personale: atan(gx/gy) direzione del cambiamento di intensità, -atan direzione del bordo
      size++;
    }
  }
  normals.resize ( size );
  return;
}


int main ( int argc, char** argv )
{
  Mat img = imread ( argv[1], CV_LOAD_IMAGE_GRAYSCALE );
  std::vector<Point2i> locations;
  findNonZero ( img,locations );

  std::vector< Vec3d > normals;
  normals.resize ( locations.size() );
  getNormalsNonZero ( img,locations,normals );

  return 0;
}
