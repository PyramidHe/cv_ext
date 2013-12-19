#include <iostream>

#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "opencv2/video/tracking.hpp"

#include <QTime>

#include "dataset_utils.h"
#include "image_statistics.h"
#include "cv_debug.h"

void drawOptFlowMap(const cv::Mat& flow, cv::Mat& cflowmap, int step, std::vector<float> &mask,
                      float tresh, const cv::Scalar& color)
{
  for(int y = 0; y < cflowmap.rows; y += step)
    for(int x = 0; x < cflowmap.cols; x += step)
      {
        if( mask.at(y*cflowmap.cols + x) > tresh )
        {
          const cv::Point2f& fxy = flow.at<cv::Point2f>(y, x);
          cv::line(cflowmap, cv::Point(x,y), cv::Point(cvRound(x+fxy.x), cvRound(y+fxy.y)),
              color);
        }
        //cv::circle(cflowmap, cv::Point(x,y), 2, color, -1);
      }
}

int main(int argc, char **argv) 
{
  QString base_dir("./");
  double size_scale = 4.0,
         depth_scale = 0.0002;
                 
  int sample_step = 1;
  
  for( int i = 1 ; i < argc - 1; i+=2 )
  {
    if( strcmp(argv[i],"-d") == 0)
    {
      base_dir = QString(argv[i+1]);
      if( !base_dir.endsWith("/") )
        base_dir +="/";      
    }
    else if( strcmp(argv[i],"-s") == 0)
      size_scale = atof(argv[i+1]);
    else if( strcmp(argv[i],"-sd") == 0)
      depth_scale = atof(argv[i+1]);
    else if( strcmp(argv[i],"-st") == 0)
      sample_step = atoi(argv[i+1]);
  }
  
  QVector< QPair<QString, QString> > filenames;
  loadTUMDatasetFilenames( base_dir, filenames );

  cv::Mat ref_img, cur_img;
  QList<cv::Mat> img_list;
  for( int i = 0; i < filenames.size(); i++ )
  {
    cv::Mat input_img = cv::imread(filenames[i].first.toAscii().data()),
            input_depth = cv::imread(filenames[i].second.toAscii().data(), CV_LOAD_IMAGE_ANYDEPTH ),
            scaled_depth;

    // Resize both images
    cv::resize(input_img, cur_img, cv::Size(0,0), 1.0/size_scale, 1.0/size_scale, cv::INTER_LINEAR );
    
    img_list.append(cur_img.clone());
    
    if( !sample_step )
    {
      ref_img = img_list.first();       
      img_list.removeFirst();
      
      cv::imshow( "Reference image", ref_img );
      cv::imshow( "Curren image", cur_img );

      cv::Mat ref_img_gl, cur_img_gl;
      cv::cvtColor(ref_img, ref_img_gl, CV_BGR2GRAY);
      cv::cvtColor(cur_img, cur_img_gl, CV_BGR2GRAY);
      
      QTime time;
      cv::Mat simple_flow, simple_cflow, farneback_flow, farneback_cflow;
      
//       time.start();
//       cv::calcOpticalFlowSF(ref_img, cur_img, simple_flow,
//                     3, 2, 4, 4.1, 25.5, 18, 55.0, 25.5, 0.35, 18, 55.0, 25.5, 10);
//       std::cout<<"compute simple optical flow: "<<time.elapsed()<<std::endl;
//       
      time.start();
//       cv::calcOpticalFlowFarneback(ref_img_gl, cur_img_gl, farneback_flow, 
//                                    0.5, 3, 15, 3, 5, 1.2, 0);
      cv::calcOpticalFlowFarneback(ref_img_gl, cur_img_gl, farneback_flow, 
                                   0.5, 3, 15, 3, 5, 1.2, 0);
      std::cout<<"compute farneback optical flow: "<<time.elapsed()<<std::endl;


      boost::shared_ptr< ImageStatistics > p_ref_stats = 
        ImageStatistics::createImageStatistics( ref_img );
      
      boost::shared_ptr< std::vector<float> > eigen_mag = p_ref_stats->getGradientMagnitudes();
        
      cv::cvtColor(ref_img_gl, farneback_cflow, CV_GRAY2BGR);
      drawOptFlowMap(farneback_flow, farneback_cflow, 2, *eigen_mag, 20, CV_RGB(0, 255, 0));
      cv::imshow("farneback_flow", farneback_cflow);



      //std::cout<<"farneback_cflow : "<<farneback_cflow<<std::endl;
//       cv::cvtColor(ref_img_gl, simple_cflow, CV_GRAY2BGR);
//       drawOptFlowMap(simple_flow, simple_cflow, 8, 1.5, CV_RGB(0, 255, 0));
//       cv::imshow("simple_flow_flow", simple_cflow);
      
      while( cv::waitKey() != 27 );
    }
    else
      sample_step--;
  }
  
}