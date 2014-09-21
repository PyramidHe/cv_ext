#include <iostream>
#include "cv_ext/3d_shapes.h"
#include "cv_ext/debug_tools.h"

int main(int argc, char** argv)
{  
  int refinements = 4;
  
  std::vector <cv::Point3f> points_icosphere, points_caps;

  cv_ext::createIcosphere( points_icosphere, refinements );
  std::cout<<"Num sphere points : "<<points_icosphere.size()<<std::endl;
  cv_ext::show3DPoints( points_icosphere );
  
  cv_ext::createIcospherePolarCap( points_caps, refinements, M_PI/4, 10 );
  std::cout<<"Num cap points : "<<points_caps.size()<<std::endl;
  cv_ext::show3DPoints( points_caps, "", true );
 
  return 0;
}