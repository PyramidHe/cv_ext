#include <stdexcept>

#include "rgbd_tracker.h"
#include "conversions.h"
#include "image_statistics.h"
#include "organized_pointcloud_projector.h"
#include "rgbd_optimizer.h"
#include "interpolations.h"
#include "debug_tools.h"
#include "simple_timer.h"

#include "posit_solver.h"


using namespace DenseRGBDAligner;

/* TODO
 * 
 * -Improve the projection
 * -Export mask threshold
 * -Ckeck cv::OPTFLOW_FARNEBACK_GAUSSIAN
 * -Idea: Take into accout the depths in the current image
 */

RGBDTracker :: RGBDTracker() :
  size_scale_(1.0),
  depth_scale_(0.001),
  sample_step_(1),
  fx_(512.0), fy_(512.0), 
  cx_(320.0), cy_(240.0),
  data_changed_(true),
  prior_set_(false),
  r_vec_(cv::Mat::zeros(3, 1, cv::DataType<double>::type)),
  t_vec_(cv::Mat::zeros(3, 1, cv::DataType<double>::type))
{
  updateCameraMatrix();
}

RGBDTracker :: ~RGBDTracker()
{

}

void RGBDTracker :: updateCameraMatrix()
{
  camera_matrix_ << fx_,  0.0,  cx_,
                    0.0,  fy_,   cy_,
                    0.0,  0.0,  1.0;
  
  camera_matrix_ *= 1.0/size_scale_;
  camera_matrix_(2, 2) = 1.0;
}

void RGBDTracker :: resetData()
{
  ref_img_ = cv::Mat(); cur_img_ = cv::Mat();
  ref_depth_ = cv::Mat(); cur_depth_ = cv::Mat();
  
  r_vec_ = cv::Mat::zeros(3, 1, cv::DataType<double>::type);
  t_vec_ = cv::Mat::zeros(3, 1, cv::DataType<double>::type);
}

void RGBDTracker :: convertData( const cv::Mat &src_rgb_img, const cv::Mat &src_depth, 
                                 cv::Mat &dest_rgb_img, cv::Mat &dest_depth )
{
  if( src_rgb_img.depth() != cv::DataType<uchar>::type || src_rgb_img.channels() != 3 || 
      src_depth.channels() != 1 ||
      !src_rgb_img.rows || !src_rgb_img.cols || 
      src_rgb_img.rows != src_depth.rows || src_rgb_img.cols != src_depth.cols )
    throw std::invalid_argument("Unsopported images");
  
  if( size_scale_ > 1.0 )
  {
    cv::resize(src_rgb_img, dest_rgb_img, cv::Size(0,0), 1.0/size_scale_, 1.0/size_scale_, cv::INTER_LINEAR );
    cv::Mat scaled_depth;
    cv::resize(src_depth, scaled_depth, cv::Size(0,0), 1.0/size_scale_, 1.0/size_scale_, cv::INTER_NEAREST );
    scaled_depth.convertTo(dest_depth, cv::DataType<float>::type, depth_scale_ );
  }
  else
  {
    dest_rgb_img = src_rgb_img;
    src_depth.convertTo(dest_depth, cv::DataType<float>::type, depth_scale_ );
  }
}
  
void RGBDTracker :: setReferenceData( const cv::Mat &rgb_img, const cv::Mat &depth )
{
  convertData( rgb_img, depth, ref_img_, ref_depth_ );
  ref_img_stats_ptr_ = cv_ext::ImageStatistics::createImageStatistics( ref_img_ );
  ref_cloud_proj_ptr_ = 
    OrganizedPointCloudProjector< pcl::PointXYZRGB > :: createFromDepth( ref_depth_, 
                                                                         ref_img_, camera_matrix_);
  data_changed_ = true;
}

void RGBDTracker :: setCurrentData( const cv::Mat &rgb_img, const cv::Mat &depth )
{
  convertData( rgb_img, depth, cur_img_, cur_depth_ );
  cur_img_stats_ptr_ = cv_ext::ImageStatistics::createImageStatistics( cur_img_ );
  cur_cloud_proj_ptr_ = 
    OrganizedPointCloudProjector< pcl::PointXYZRGB > :: createFromDepth( cur_depth_, 
                                                                         cur_img_, camera_matrix_);
  data_changed_ = true;
}

void RGBDTracker :: appendData( const cv::Mat &rgb_img, const cv::Mat &depth )
{
  ref_img_ = cur_img_;
  ref_depth_ = cur_depth_;
  ref_img_stats_ptr_ = cur_img_stats_ptr_;
  ref_cloud_proj_ptr_ = cur_cloud_proj_ptr_;
  setCurrentData( rgb_img, depth );
}

void RGBDTracker :: setPriorTransormation( Eigen::Matrix4d &g_mat )
{
  cv_ext::transfMat2Exp<double>( g_mat, r_vec_, t_vec_ );
  prior_set_ = true;
}

const typename pcl::PointCloud< pcl::PointXYZRGB >::Ptr RGBDTracker :: 
  getReferencePCLCloud() const
{
  if( ref_img_.empty() )
    throw std::logic_error("Reference image not set");
  
  return ref_cloud_proj_ptr_->getUnorganizedPCLCloud();
}

const typename pcl::PointCloud< pcl::PointXYZRGB >::Ptr RGBDTracker :: 
  getCurrentPCLCloud() const
{
  if( cur_img_.empty() )
    throw std::logic_error("Current image not set");
  
  return cur_cloud_proj_ptr_->getUnorganizedPCLCloud();
  
}

void RGBDTracker :: computeInitialGuess(const cv::Mat &flow, 
                                        const cv::Mat &cloud, 
                                        const cv::Mat &mask )
{
  std::vector<cv::Point2f> img_pts;
  std::vector<cv::Point3f> pts_3D;

  img_pts.resize( flow.total() );
  pts_3D.resize( flow.total() );
  
  int i_pt = 0;
  for(int y = 0; y < flow.rows; y+= sample_step_ )
  {
    const cv::Point2f *flow_p = flow.ptr<cv::Point2f>(y);
    const cv::Point3f *cloud_p = cloud.ptr<cv::Point3f>(y);
    const uchar *mask_p = mask.ptr<uchar>(y);
    
    for(int x = 0; x < flow.cols; x+= sample_step_, 
                                  flow_p += sample_step_, 
                                  cloud_p += sample_step_,
                                  mask_p += sample_step_ )
    {
      if( *mask_p )
      {
        const cv::Point2f& fxy = *flow_p;
        img_pts[i_pt] = cv::Point2f(float(x)+fxy.x, float(y)+fxy.y);
        pts_3D[i_pt++] = *cloud_p;
      }
    }
  }
  
  img_pts.resize(i_pt);
  pts_3D.resize(i_pt);
  
  cv::Mat1d cv_cam_mat(3,3);
  cv_ext::eigen2openCv<double>( camera_matrix_, cv_cam_mat );


  cv_ext::SimpleTimer timer;
  timer.reset();

//#define GIORGIO
#ifndef GIORGIO
  // NOTE It seems to work better with CV_ITERATIVE flag and NO ransac (i.e., solvePnPRansac)
  cv::solvePnP/*Ransac*/(pts_3D, img_pts, cv_cam_mat, cv::Mat(), r_vec_, t_vec_, true );
  std::cout<<"NON GIORGIO :"<<timer.elapsedTimeMs()<<std::endl;;
 #else
  
  PositSolver solver;
  solver.maxError = 50;
  Eigen::Matrix4d g_mat;
  cv_ext::exp2TransfMat<double>(r_vec_, t_vec_, g_mat);
  solver.K = camera_matrix_.cast<float>();
  solver.T = g_mat.cast<float>();
  //std::cout<<"T :"<<std::endl<<solver.T.matrix()<<std::endl<<"K : "<<solver.K<<std::endl;
  Vector3fVector modelPoints;
  Vector2fVector imagePoints;
  
  modelPoints.resize(pts_3D.size());
  imagePoints.resize(img_pts.size());
  
  for(int i = 0; i < pts_3D.size(); i++)
  {
    modelPoints[i].x() = pts_3D[i].x;
    modelPoints[i].y() = pts_3D[i].y;
    modelPoints[i].z() = pts_3D[i].z;
    
    imagePoints[i].x() = img_pts[i].x;
    imagePoints[i].y() = img_pts[i].y;
  }
  
  solver.modelPoints = modelPoints;
  solver.imagePoints = imagePoints;
  
  for (int i = 0; i< 10; i++)
  {
    solver.oneRound();
    float e= solver.error;
    //std::cout <<  i << "\t" << e <<  "\t" << solver.inside << "\t" << solver.inliers << std::endl;
  }

  g_mat = solver.T.matrix().cast<double>();
  cv_ext::transfMat2Exp<double>(g_mat, r_vec_, t_vec_);
  std::cout<<"GIORGIO :"<<timer.elapsedTimeMs()<<std::endl;
#endif
  
}

void RGBDTracker :: correctPointsDepths( const cv::Mat &flow, const cv::Mat &src_cloud, 
                                         cv::Mat &dst_cloud, const cv::Mat &mask )

{ 
  std::vector<cv::Point2f> src_pts, dst_pts;
  
  for(int y = 0; y < flow.rows; y++ )
  {
    const cv::Point2f *flow_p = flow.ptr<cv::Point2f>(y);
    const uchar *mask_p = mask.ptr<uchar>(y);
    
    for(int x = 0; x < flow.cols; x++, flow_p++, mask_p++ )
    {
      if( *mask_p )
      {
        const cv::Point2f& fxy = *flow_p;
        src_pts.push_back(cv::Point2f(float(x), float(y)));
        dst_pts.push_back(cv::Point2f(float(x)+fxy.x, float(y)+fxy.y)); 
      }
    }
  }
  cv::Mat src_pts_mat(src_pts), dst_pts_mat(dst_pts), pts_4D(4, src_pts.size(), cv::DataType<float>::type);
  Eigen::Matrix<double, 3, 4> basic_proj_mat, proj_mat1, proj_mat2;
  Eigen::Matrix4d g_mat;
  
  basic_proj_mat.block<3,3>(0,0) = camera_matrix_;
  basic_proj_mat.block<3,1>(0,3).setZero();
  cv_ext::exp2TransfMat<double>(r_vec_, t_vec_, g_mat );
  std::cout<<"g_mat : "<<g_mat<<std::endl;
  proj_mat1 = basic_proj_mat*Eigen::Matrix4d::Identity();
  proj_mat2 = basic_proj_mat*g_mat;
  
  dst_cloud = src_cloud.clone();
  
  cv::Mat_<double> cv_proj_mat1, cv_proj_mat2;
  cv_ext::eigen2openCv<double, 3, 4>(proj_mat1, cv_proj_mat1);
  cv_ext::eigen2openCv<double, 3, 4>(proj_mat2, cv_proj_mat2);
  
  cv::triangulatePoints( cv_proj_mat1, cv_proj_mat2, src_pts, dst_pts, pts_4D );
  
  int i_pt = 0;
  for(int y = 0; y < flow.rows; y++ )
  {
    const uchar *mask_p = mask.ptr<uchar>(y);
    const cv::Point3f *cloud_p = dst_cloud.ptr<cv::Point3f>(y);
    for(int x = 0; x < flow.cols; x++, mask_p++, cloud_p++ )
    {
      if( *mask_p )
      {
        float norm_factor = pts_4D.at<float>(3,i_pt);
        cv::Point3f c_p(pts_4D.at<float>(0,i_pt)/norm_factor, 
                        pts_4D.at<float>(1,i_pt)/norm_factor,
                        pts_4D.at<float>(2,i_pt)/norm_factor);
        std::cout<<"before : "<<*cloud_p<<"after : "<<c_p<<std::endl;
        i_pt++;
      }
    }
  }
}

void RGBDTracker :: track( bool use_prev_transformation )
{
  if( ref_img_.empty() )
    throw std::logic_error("Reference image not set");
  
  if( cur_img_.empty() )
    throw std::logic_error("Current image not set");
    
  if( ref_img_.rows != cur_img_.rows || 
      ref_img_.cols != cur_img_.cols )
    throw std::invalid_argument("Input images sizes don't match");
  
  // In case, reset the old transformation
  if( !use_prev_transformation && !prior_set_ )
  {
    r_vec_ = cv::Mat::zeros(3, 1, cv::DataType<double>::type);
    t_vec_ = cv::Mat::zeros(3, 1, cv::DataType<double>::type);
  }
  
  const cv::Mat &ref_img_gl = ref_img_stats_ptr_->getIntensitiesImage(),
                &cur_img_gl = cur_img_stats_ptr_->getIntensitiesImage();
          
  cv::Mat optical_flow, dbg_flow_img;
  
  // TODO Check here!
  bool use_gaussian = true;
  
  // NOTE DualTVL1 obtains almost the same of Farneback, buth with takes more time
//   // TODO Ckeck cv::OPTFLOW_FARNEBACK_GAUSSIAN flag!
  cv::calcOpticalFlowFarneback( ref_img_gl, cur_img_gl, optical_flow, 
                                0.5, 3, 15, 3, 5, 1.2, use_gaussian?cv::OPTFLOW_FARNEBACK_GAUSSIAN:0);

//   cv::Ptr<cv::DenseOpticalFlow> tvl1 = cv::createOptFlow_DualTVL1();
//   tvl1->calc(ref_img_gl, cur_img_gl, optical_flow);

//     cv::calcOpticalFlowSF(cv::Mat(ref_img_gl), cv::Mat(cur_img_gl), optical_flow, 3, 2, 4);//, 4.1, 25.5, 18, 55.0, 25.5, 0.35, 18, 55.0, 25.5, 10);
    
//   cv::Mat mat1 = ref_img_gl, mat2 = cur_img_gl;
//     cv::calcOpticalFlowSF(mat1,mat2, optical_flow, 3, 4, 8);
    
  const cv::Mat &ref_organized_cloud = ref_cloud_proj_ptr_->getOrganizedOpenCvCloud();
  const cv::Mat &ref_depth_mask =  ref_cloud_proj_ptr_->getDepthMask(),
                &cur_depth_mask =  cur_cloud_proj_ptr_->getDepthMask();

  const cv::Mat &ref_grad_mag = ref_img_stats_ptr_->getGradientMagnitudesImage(), 
                                ref_stat_mask( ref_grad_mag.rows, ref_grad_mag.cols, cv::DataType<uchar>::type); 
  
  // TODO : export the threshold
  cv::threshold( ref_grad_mag, ref_stat_mask, /*threshold*/ 10, 255, cv::THRESH_BINARY );
  
  cv::Mat flow_mask = ref_depth_mask & ref_stat_mask;
  
//   cv_ext::showDebugImage(ref_img_gl, "ref_img_gl", true, 10);
//   cv_ext::showDebugImage(flow_mask, "flow_mask");
//   
//   cv::Mat debug_flow = cv_ext::drawDenseOptFlow(optical_flow, ref_img_gl, 8,
//                                                   cv::Scalar(0,0,255), flow_mask);
//   cv_ext::showDebugImage(debug_flow, "optical_flow");
  
  computeInitialGuess( optical_flow, ref_organized_cloud, flow_mask );
  

//   boost::shared_ptr< std::vector<float> > ref_intensities_ptr = 
//     ref_img_stats_ptr_->getIntensities( ref_depth_mask );
//   std::vector<float> ref_intensities = *ref_intensities_ptr;
  
  Eigen::Matrix4d g_mat;
  cv_ext::exp2TransfMat<double>(r_vec_, t_vec_, g_mat );
  
  boost::shared_ptr< std::vector<cv::Point2f> > ref_coords_ptr = 
    cur_cloud_proj_ptr_->projectCloud(g_mat.inverse(), true );

  std::vector<cv::Point2f> &ref_coords = *ref_coords_ptr;
  cv::Mat proj_cur_img = cv::Mat(cur_depth_mask.rows, cur_depth_mask.cols, 
                                 cv::DataType<uchar>::type, cvScalarAll(0) ),
          proj_cur_img_mask = cv::Mat(cur_depth_mask.rows, cur_depth_mask.cols, 
                                cv::DataType<uchar>::type, cvScalarAll(0) );
  
  int i_pt = 0;
  for(int y = 0; y < cur_depth_mask.rows; y++ )
  {
    const uchar *mask_p = cur_depth_mask.ptr<uchar>(y);
    for(int x = 0; x < cur_depth_mask.cols; x++, mask_p++ )
    {
      if( *mask_p )
      {
        cv::Point2f pix = ref_coords[i_pt++];
        if( pix.x > 0 && pix.y > 0 && 
            pix.x < cur_depth_mask.cols - 1 && 
            pix.y < cur_depth_mask.rows - 1 )
        {
          proj_cur_img.at<uchar> ( y, x ) = 
            uchar(cv_ext::bilinearInterp<uchar>(ref_img_gl, pix.x, pix.y));
          proj_cur_img_mask.at<uchar> ( y, x ) = 255;
        }
      }
    }
  }

//   //TODO Improve this projection: i.e., start to 
//   // each destination pixel and pick the intensity intepolated on the source
//   int cur_coords_size = cur_coords.size();
//   for(int i = 0; i< cur_coords_size; i++)
//   {
//     cv::Point2f pix = cur_coords[i];
//     int x = round(pix.x), y = round(pix.y);
//     if( x >= 0 && y >= 0 && x < ref_depth_mask.cols && y < ref_depth_mask.rows )
//     {
//       proj_cur_img.at<uchar> ( y, x ) = uchar(ref_intensities[i]);
//       proj_cur_img_mask.at<uchar> ( y, x ) = 255;
//     }
//   }
  
//   cv_debug::showDebugImage(cur_img_gl, "cur_img");
//   cv_debug::showDebugImage(proj_cur_img, "proj_cur_img");
  
  cv::Mat optical_flow2, cur_img_gl_tmp = cur_img_gl&proj_cur_img_mask;
  cv::calcOpticalFlowFarneback( proj_cur_img, cur_img_gl_tmp , optical_flow2, 
                              0.5, 3, 15, 5, 5, 1.2, use_gaussian?cv::OPTFLOW_FARNEBACK_GAUSSIAN:0);

//   tvl1->calc(proj_cur_img, cur_img_gl_tmp , optical_flow2);
  
  optical_flow += optical_flow2;
  flow_mask &= cur_img_gl_tmp;
  computeInitialGuess( optical_flow, ref_organized_cloud, flow_mask );

  
//   cv::Mat proj_cur_img2 = cv::Mat(ref_depth_mask.rows, ref_depth_mask.cols, 
//                                  cv::DataType<uchar>::type, cvScalarAll(0) );
//   
//   for(int y = 0; y < optical_flow2.rows; y++ )
//   {
//     const cv::Point2f *flow_p = optical_flow2.ptr<cv::Point2f>(y);
//     uchar *proj_cur_img2_p = proj_cur_img2.ptr<uchar>(y);
//     for(int x = 0; x < optical_flow2.cols; x++, flow_p++, proj_cur_img2_p++ )
//     {
//       const cv::Point2f& fxy = *flow_p;
//       float px = float(x)-fxy.x, py = float(y)-fxy.y;
//       if( px > 0.0f && py > 0.0f && 
//           px < float(optical_flow2.cols - 1) && 
//           py < float(optical_flow2.rows - 1))
//       {
//         *proj_cur_img2_p = uchar(cv_interp::bilinearInterp<uchar>(proj_cur_img, px, py));
//       }
//     }
//   }

  
#if 0
  cv_ext::exp2TransfMat<double>(r_vec_, t_vec_, g_mat );
  
  ref_coords_ptr = cur_cloud_proj_ptr_->projectCloud(g_mat.inverse(), true );

  std::vector<cv::Point2f> &ref_coords2 = *ref_coords_ptr;
  proj_cur_img = cv::Mat(cur_depth_mask.rows, cur_depth_mask.cols, 
                                 cv::DataType<uchar>::type, cvScalarAll(0) );
  proj_cur_img_mask = cv::Mat(cur_depth_mask.rows, cur_depth_mask.cols, 
                                 cv::DataType<uchar>::type, cvScalarAll(0) );
  
  i_pt = 0;
  for(int y = 0; y < cur_depth_mask.rows; y++ )
  {
    const uchar *mask_p = cur_depth_mask.ptr<uchar>(y);
    for(int x = 0; x < cur_depth_mask.cols; x++, mask_p++ )
    {
      if( *mask_p )
      {
        cv::Point2f pix = ref_coords2[i_pt++];
        if( pix.x > 0 && pix.y > 0 && 
            pix.x < cur_depth_mask.cols - 1 && 
            pix.y < cur_depth_mask.rows - 1 )
        {
          proj_cur_img.at<uchar> ( y, x ) = 
            uchar(cv_ext::bilinearInterp<uchar>(ref_img_gl, pix.x, pix.y));
          proj_cur_img_mask.at<uchar> ( y, x ) = 255;
        }
      }
    }
  }
  cv_debug::showDebugImage(proj_cur_img, "proj_cur_img2");

  cv::Mat debug_flow = cv_debug::drawDenseOptFlow(optical_flow2, ref_img_gl, 4,
                                                  cv::Scalar(0,0,255), flow_mask);
  cv_debug::showDebugImage(debug_flow, "optical_flow2");
  
#endif

  

    
//   cv::Mat ref_corrected_organized_cloud;
//   correctPointsDepths( optical_flow, ref_organized_cloud, ref_corrected_organized_cloud, flow_mask );  
    
//   cv::Mat debug_flow2 = cv_debug::drawDenseOptFlow(optical_flow2, cur_img_gl, 8, cv::Scalar(0,0,255), proj_cur_img_mask);
//   cv_debug::showDebugImage(debug_flow2, "optical_flow2");
//   
//   cv::Mat debug_flow = cv_debug::drawDenseOptFlow(optical_flow, ref_img_gl, 8, cv::Scalar(0,0,255), proj_cur_img_mask);
//   cv_debug::showDebugImage(debug_flow, "optical_flow");
//   
//   std::cout<<"optical_flow :"<<std::endl<<optical_flow2<<std::endl;
//   cv_debug::showDebugImage(proj_cur_img,"proj_cur_img");
//   cv_debug::showDebugImage(cur_img_gl,"cur_ref_img");
  
  
    #if 0
  
  RGBDOptimizer optimizer;
  //optimizer.setMaxIterations(20);
  optimizer.setStatistics(ref_img_stats_ptr_, cur_img_stats_ptr_, ref_cloud_proj_ptr_ );
  //std::cout<<"Initial residual"<<std::endl;
  //optimizer.debugView( "Init residual");

    
  optimizer.setParams( r_vec_, t_vec_ );

  std::cout<<"Initial guess"<<std::endl;
  optimizer.debugView( "initial guess");
  
  
//       time.start(); 
  optimizer.optimize();
//       std::cout<<"optimize: "<<time.elapsed()<<std::endl;
  
  std::cout<<"Final residual"<<std::endl;
  optimizer.debugView( "Final residual");
  optimizer.getParams( r_vec_, t_vec_ );
      
  while ( cv::waitKey() != 27);
  
#endif
  
  data_changed_ = false;
  prior_set_ = false;
}

Eigen::Matrix4d RGBDTracker :: getTransormation()
{ 
  Eigen::Matrix4d g_mat;
  cv_ext::exp2TransfMat<double>( r_vec_, t_vec_, g_mat );
  return g_mat; 
}