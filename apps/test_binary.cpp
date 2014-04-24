#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include "opencv2/core/core.hpp"

#include "debug_tools.h"


using namespace cv;



int main(int argc, char** argv)
{
  
  Mat img= imread(argv[1], CV_LOAD_IMAGE_GRAYSCALE);
  
  std::vector<Point2i> locations;
  findNonZero(img,locations);   
  
  return 0;
}