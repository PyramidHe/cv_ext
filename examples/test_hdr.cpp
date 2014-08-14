#include <iostream>
#include <fstream>
#include <string>
#include <sstream>

#include "cv_ext/cv_ext.h"

void loadExposureSeq ( std::string path, std::vector<cv::Mat>& images, std::vector<float>& times )
{
  path = path + std::string ( "/" );
  std::ifstream list_file ( ( path + "list.txt" ).c_str());
  std::string name;
  float val;
  while ( list_file >> name >> val )
  {
    cv::Mat img = cv::imread ( path + name, cv::IMREAD_GRAYSCALE );
    images.push_back ( img );
    times.push_back ( 1.0/val );
    cv_ext::showDebugImage ( img,name, true, 10);
  }
  list_file.close();
}


int main ( int argc, char**argv )
{
  std::vector<cv::Mat> images;
  std::vector<float> times;
  
  if( argc > 2)
    return -1;
    
  loadExposureSeq ( argv[1], images, times );
    
  cv_ext::SimpleTimer timer;

  cv::Mat hdr, ldr;
  
  cv_ext::HDR<uchar>hdr_obj;
  hdr_obj.enableParallelism ( true );
  
  timer.reset();

  hdr_obj.mergeDebevec ( images, times, hdr );
  
  std::cout<<"mergeDebevec() elapsed time : "<<timer.elapsedTimeMs() <<std::endl;
 
  timer.reset();
  
  hdr_obj.tonemapGamma ( hdr, ldr, 2.2);

  std::cout<<"tonemapGamma() elapsed time : "<<timer.elapsedTimeMs() <<std::endl;

  cv_ext::showDebugImage ( ldr,"cv_ext ldr" );

  cv::Mat hdr_rgb(hdr.size(), cv::DataType<cv::Vec3f>::type );
  cv::cvtColor(hdr, hdr_rgb, cv::COLOR_GRAY2BGR );
  
  cv::Ptr<cv::TonemapMantiuk> tonemap = cv::createTonemapMantiuk( 2.2 );
  tonemap->process(hdr_rgb, ldr);
  
  cv_ext::showDebugImage ( ldr,"cv_ext + OpenCV ldr" );
    
  std::vector<cv::Mat> images_rgb(images.size());
  for(int i = 0; i < images.size(); i++)
  {
    images_rgb[i] = cv::Mat(images[i].size(), cv::DataType<cv::Vec3b>::type );
    cv::cvtColor(images[i], images_rgb[i], cv::COLOR_GRAY2BGR );
  }
  
  cv::Ptr<cv::MergeDebevec> merge_debevec = cv::createMergeDebevec();
  merge_debevec->process(images_rgb, hdr, times );
  
  //cv::Ptr<cv::TonemapMantiuk> tonemap = cv::createTonemapMantiuk( 2.2 );
  tonemap->process(hdr, ldr);

  cv_ext::showDebugImage ( ldr,"OpenCV ldr" );
  
  return 0;
}
