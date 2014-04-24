#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include "opencv2/core/core.hpp"

#include "debug_tools.h"


using namespace cv;

// get coordinates of pixels with a given value
void findPixel( int color, Mat &img,vector<Point2i> &locations )
{
 //if images has not one channel exits from the program
 if (img.channels()!=1)
 { 
    std::cout<< "Error in function findPixel: image passed as argument is not in grayscale format" << std::endl << std::endl;
    exit(0);
 }
 for( int i=0; i<img.cols; i++)
   for(int j=0; j<img.rows; j++) 
      if( (int)img.at<uchar>(i,j)==color)
	locations.push_back(Point2i(i,j)); 

 return;
}

int main(int argc, char** argv)
{
  
  Mat img= imread(argv[1], CV_LOAD_IMAGE_GRAYSCALE);
  
  std::vector<Point2i> locations;
  findPixel(255,img,locations);   
  
  return 0;
}