#include <iostream>

#include <QTime>
#include <QList>

#include "dataset_utils.h"
#include "cloud_visualizer.h"
#include "rgbd_optimizer.h"
#include "cv_debug.h"
#include "cv_conversions.h"

#include <pcl/common/transforms.h>

// TODO transormation in double



int main(int argc, char **argv) 
{
  while(1)
    cv_conv::testCvConv();
  return 0;
  QString base_dir("./");
  double size_scale = 1.0,
         depth_scale = 0.0002;
         
  float fx = 517.30, fy = 516.50, 
        cx = 318.60, cy = 255.30;
        
  int sample_step = 1;
  
  for( int i = 1 ; i < argc - 1; i+=2 )
  {
    if( strcmp(argv[i],"--base_dir") == 0)
    {
      base_dir = QString(argv[i+1]);
      if( !base_dir.endsWith("/") )
        base_dir +="/";      
    }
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
  loadTUMDatasetFilenames( base_dir, filenames );
  
  cv::Mat ref_img, cur_img, ref_depth, cur_depth;
  QList<cv::Mat> img_list, depth_list;
  cv::Vec3f r_vec = cv::Vec3f(0,0,0), t_vec =  cv::Vec3f(0,0,0),
            r_vec_out = cv::Vec3f(0,0,0), t_vec_out =  cv::Vec3f(0,0,0);
 
  Eigen::Matrix4d g_tot = Eigen::Matrix4d::Identity(), g_cur;
  
  boost::shared_ptr<pcl::visualization::PCLVisualizer> viewer (new pcl::visualization::PCLVisualizer ("3D Viewer"));
  viewer->setBackgroundColor (0, 0, 0);
  //viewer->addCoordinateSystem (1.0);
  viewer->initCameraParameters ();
  
  
  std::string base_cloud_name("cloud");
  
  for( int i = 0; i < filenames.size(); i++ )
  {
    cv::Mat input_img = cv::imread(filenames[i].first.toAscii().data()),
            input_depth = cv::imread(filenames[i].second.toAscii().data(), CV_LOAD_IMAGE_ANYDEPTH ),
            scaled_depth;

    // Resize both images
    cv::resize(input_img, cur_img, cv::Size(0,0), 1.0/size_scale, 1.0/size_scale, cv::INTER_LINEAR );
    cv::resize(input_depth, scaled_depth, cv::Size(0,0), 1.0/size_scale, 1.0/size_scale, cv::INTER_NEAREST );
    // Scale the depth image
    scaled_depth.convertTo(cur_depth, CV_32F, depth_scale );
    
    img_list.append(cur_img.clone());
    depth_list.append(cur_depth.clone());
    
    if( !sample_step )
    {
      ref_img = img_list.first(); 
      ref_depth = depth_list.first();
      
      img_list.removeFirst();
      depth_list.removeFirst();
      
//       // DEBUG CODE
//       cv::Mat cur_depth_dbg, ref_depth_dbg;
//       cv::normalize(ref_depth, ref_depth_dbg, 0, 255, cv::NORM_MINMAX, CV_8U);
//       cv::normalize(cur_depth, cur_depth_dbg, 0, 255, cv::NORM_MINMAX, CV_8U);      
//       cv::imshow( "Reference image", ref_img );
//       cv::imshow( "Reference depth", ref_depth_dbg );
//       cv::imshow( "Curren image", cur_img );
//       cv::imshow( "Curren depth", cur_depth_dbg );

      QTime time;
      time.start();
      
      boost::shared_ptr< ImageStatistics > p_ref_stats = 
        ImageStatistics::createImageStatistics( ref_img );
      boost::shared_ptr< ImageStatistics > p_cur_stats = 
        ImageStatistics::createImageStatistics( cur_img );
      
      cout<<"createImageStatistics: "<<time.elapsed()<<endl;
      
      time.start();
  
//       pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud = 
//         pcl_depth_bridge.convertRgbD2PointCloud( ref_depth, cur_img );
      

//       boost::shared_ptr< PointCloudProjector< pcl::PointXYZRGB > > p_ref_cloud_projector =
//           PointCloudProjector< pcl::PointXYZRGB > :: createFromDepth( ref_depth, ref_img, camera_matrix);
//       
//       boost::shared_ptr< PointCloudProjector< pcl::PointXYZRGB > > p_cur_cloud_projector =
//           PointCloudProjector< pcl::PointXYZRGB > :: createFromDepth( cur_depth, cur_img, camera_matrix);
      
      cout<<"convertRgbD2PointCloud: "<<time.elapsed()<<endl;

//       const pcl::PointCloud<pcl::PointXYZRGB>::Ptr p_ref_pcl_cloud = p_ref_cloud_projector->getPCLCloud();
//       const pcl::PointCloud<pcl::PointXYZRGB>::Ptr p_cur_pcl_cloud = p_cur_cloud_projector->getPCLCloud();
//       pcl::PointCloud<pcl::PointXYZRGB>::Ptr transf_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
//       
//       const std::vector<cv::Point3f> &ref_cloud = p_ref_cloud_projector->getCloud();
//       const cv::Mat depth_mask =  p_ref_cloud_projector->getDepthMask();
//       
      cv::Mat ref_img_gl, cur_img_gl;
      cv::cvtColor(ref_img, ref_img_gl, CV_BGR2GRAY);
      cv::cvtColor(cur_img, cur_img_gl, CV_BGR2GRAY);
      
      cv::Mat farneback_flow, dbg_flow_img;
      
      time.start();

      cv::calcOpticalFlowFarneback(ref_img_gl, cur_img_gl, farneback_flow, 
                                   0.5, 3, 15, 3, 5, 1.2, 0);
      
      std::cout<<"compute farneback optical flow: "<<time.elapsed()<<std::endl;

      boost::shared_ptr< std::vector<float> > flow_mask = 
        p_ref_stats->getGradientMagnitudes();
        
      cv::cvtColor(ref_img_gl, dbg_flow_img, CV_GRAY2BGR);
      
      time.start();
      
//       computeInitialGuess(farneback_flow, depth_mask, 
//                           *flow_mask, ref_cloud, 2, 50, camera_matrix, r_vec, t_vec);
//       std::cout<<"solvepnp: "<<time.elapsed()<<std::endl;
// 
//       cv_debug::drawDenseOptFlow( farneback_flow, dbg_flow_img, 4, 
//                                    CV_RGB(0, 255, 0), *flow_mask );      
//       cv::imshow("farneback_flow", dbg_flow_img);

      
//       cv::Mat depth_mask = p_pcp->getDepthMask();
//       
//       
//       //cv_debug::showDebugImage(depth_mask,"Depth mask");
//       boost::shared_ptr<pcl::visualization::PCLVisualizer> viewer = rgbVis ( pcl_cloud );
//       viewer->spin();
      
      //RGBDOptimizer optimizer;
      //optimizer.setStatistics(p_ref_stats, p_cur_stats, p_ref_cloud_projector );
      //optimizer.debugView( "Init residual");
      
      //optimizer.setParams( r_vec, t_vec  );
      //optimizer.debugView( "initial guess");
      
//       time.start(); 
      //optimizer.optimize();
//       std::cout<<"optimize: "<<time.elapsed()<<std::endl;
      //optimizer.debugView( "Final residual");
      // optimizer.getParams( r_vec_out, t_vec_out  );
      
      cv::Mat r = cv::Mat(r_vec_out), t = cv::Mat(t_vec_out);
      std::cout<<"r_vec_out :"<<r<<std::endl<<"t_vec_out :"<<t<<std::endl;
      cv_conv::exp2TransfMat<double>( r, t, g_cur );
      cout<<"g_cur:"<<endl<<g_cur;
      g_tot = g_cur*g_tot;
      //std::cout<<"t_vec_out :"<<t_vec_out<<std::endl;
      
      Eigen::Matrix4f g_tot_inv = g_tot.inverse().cast<float>();
      
     // pcl::transformPointCloud ( *p_cur_pcl_cloud, *transf_cloud, g_tot_inv );
      
   
    //pcl::visualization::PointCloudColorHandlerRGBField<pcl::PointXYZRGB> rgb(transf_cloud);
    //std::string cloud_name(base_cloud_name);
  
    std::stringstream sstm;
    sstm << base_cloud_name << i;

    if(i%3 == 0)
    {
      //viewer->addPointCloud<pcl::PointXYZRGB> (transf_cloud, rgb, sstm.str());
    
      //viewer->addPointCloud<pcl::PointXYZRGB> (transf_cloud, rgb, "cloud");
      viewer->setPointCloudRenderingProperties (pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, sstm.str());
      viewer->spinOnce();
    }
      //viewer->removePointCloud("cloud");
//       while ( !viewer->wasStopped())
//       {
//         viewer->spinOnce(100);
//         boost::this_thread::sleep (boost::posix_time::microseconds (100000));
//       }
      
//       while( cv::waitKey() != 27 );
    }
    else
      sample_step--;
  }

  return 0;
}