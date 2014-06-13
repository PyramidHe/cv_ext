#include <iostream>

#include <QTime>
#include <QList>

#include "dataset_utils.h"
#include "cloud_visualizer.h"
#include "rgbd_tracker.h"
#include "debug_tools.h"
#include "conversions.h"

#include <pcl/common/transforms.h>

// TODO transormation in double


int main(int argc, char **argv) 
{
  QString base_dir("./");
  double size_scale = 1.0,
         depth_scale = 0.0002;
         
  double fx = 517.30, fy = 516.50, 
         cx = 318.60, cy = 255.30;
        
  int data_step = 1, sample_step = 1;
  
  for( int i = 1 ; i < argc - 1; i+=2 )
  {
    if( strcmp(argv[i],"--base_dir") == 0)
      base_dir = QString(argv[i+1]);
    else if( strcmp(argv[i],"--data_step") == 0)
      data_step = atoi(argv[i+1]);
    else if( strcmp(argv[i],"--size_scale") == 0)
      size_scale = atof(argv[i+1]);
    else if( strcmp(argv[i],"--depth_scale") == 0)
      depth_scale = atof(argv[i+1]);
    else if( strcmp(argv[i],"--sample_step") == 0)
      sample_step = atoi(argv[i+1]);
    else if( strcmp(argv[i],"--fx") == 0)
      fx = atof(argv[i+1]);
    else if( strcmp(argv[i],"--fy") == 0)
      fy = atof(argv[i+1]);
    else if( strcmp(argv[i],"--cx") == 0)
      cx = atof(argv[i+1]);
    else if( strcmp(argv[i],"--cy") == 0)
      cy = atof(argv[i+1]);
  }
    
  QVector< QPair<QString, QString> > filenames;
  QVector< Eigen::Matrix4d > priors;
  //loadTUMDatasetFilenames( base_dir, filenames );
  //loadStandardFilenames( base_dir, filenames );
  loadFilenamesOdom(base_dir, filenames, priors );
//   cv::Mat ref_img, cur_img, ref_depth, cur_depth;
//   QList<cv::Mat> img_list, depth_list;
  
  Eigen::Matrix4d g_tot = Eigen::Matrix4d::Identity();
  
  RGBDTracker rgbd_tracker;
  rgbd_tracker.setSizeScaleFactor(size_scale);
  rgbd_tracker.setDepthScaleFactor(depth_scale);
  rgbd_tracker.setImageSampleStep(sample_step);
  rgbd_tracker.setCameraIntrinsicParameters(fx, fy, cx, cy);
  
  boost::shared_ptr<pcl::visualization::PCLVisualizer> 
    viewer (new pcl::visualization::PCLVisualizer ("3D Viewer"));
  viewer->setBackgroundColor (0, 0, 0);
  //viewer->addCoordinateSystem (1.0);
  viewer->initCameraParameters ();
  
  
  std::string base_cloud_name("cloud");
  
  int step = data_step;
  bool initilized = false;
  
  for( int i = 0; i < filenames.size(); i++ )
  { 
//     img_list.append(cur_img);
//     depth_list.append(cur_depth);
    std::cout<<i<<std::endl;
    // 240
    if( !initilized )
    {
      cv::Mat rgb_img = cv::imread(filenames[i].first.toAscii().data()),
        depth_img = cv::imread(filenames[i].second.toAscii().data(), CV_LOAD_IMAGE_ANYDEPTH );
      rgbd_tracker.appendData(rgb_img, depth_img);
      initilized = true;
    }
    else if( !--step )
    {
      step = data_step;
      
      cv::Mat rgb_img = cv::imread(filenames[i].first.toAscii().data()),
        depth_img = cv::imread(filenames[i].second.toAscii().data(), CV_LOAD_IMAGE_ANYDEPTH );
      
      rgbd_tracker.appendData(rgb_img, depth_img);
//       if( !priors.empty() )
//       {
//         Eigen::Matrix4d prior = priors[i - data_step].inverse()*priors[i];
//         rgbd_tracker.setPriorTransormation(prior);
//       }
      rgbd_tracker.track(false);
      Eigen::Matrix4d g_cur = rgbd_tracker.getTransormation(); 
      const pcl::PointCloud< pcl::PointXYZRGB >::Ptr 
        pcl_cloud_p = rgbd_tracker.getCurrentPCLCloud(), transf_cloud(new pcl::PointCloud< pcl::PointXYZRGB >);
      
      // TODO check here
      g_tot = g_cur*g_tot;
      Eigen::Matrix4f g_tot_inv = g_tot.inverse().cast<float>();
      
      pcl::transformPointCloud ( *pcl_cloud_p, *transf_cloud, g_tot_inv );
        
      pcl::visualization::PointCloudColorHandlerRGBField<pcl::PointXYZRGB> rgb(transf_cloud);
      std::string cloud_name(base_cloud_name);
  
      std::stringstream sstm;
      sstm << base_cloud_name << i;
      
      if(i%3 == 0)
      {
        viewer->addPointCloud<pcl::PointXYZRGB> (transf_cloud, rgb, sstm.str());
        viewer->setPointCloudRenderingProperties (pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, sstm.str());
        viewer->spinOnce(100);
      }
    
//       // DEBUG CODE
//       cv::Mat cur_depth_dbg, ref_depth_dbg;
//       cv::normalize(ref_depth, ref_depth_dbg, 0, 255, cv::NORM_MINMAX, cv::DataType<uchar>::type);
//       cv::normalize(cur_depth, cur_depth_dbg, 0, 255, cv::NORM_MINMAX, cv::DataType<uchar>::type);      
//       cv::imshow( "Reference image", ref_img );
//       cv::imshow( "Reference depth", ref_depth_dbg );
//       cv::imshow( "Curren image", cur_img );
//       cv::imshow( "Curren depth", cur_depth_dbg );

       
//       cv_debug::drawDenseOptFlow( farneback_flow, dbg_flow_img, 4, 
//                                    CV_RGB(0, 255, 0), *flow_mask );      
//       cv::imshow("farneback_flow", dbg_flow_img);

      
//       QTime time;
//       time.start();
//       // 
//       cout<<"createImageStatistics: "<<time.elapsed()<<endl;
      

      //viewer->removePointCloud("cloud");
//       while ( !viewer->wasStopped())
//       {
//         viewer->spinOnce(100);
//         boost::this_thread::sleep (boost::posix_time::microseconds (100000));
//       }
      
//       while( cv::waitKey() != 27 );
    }
  }

  viewer->spin();
  return 0;
}