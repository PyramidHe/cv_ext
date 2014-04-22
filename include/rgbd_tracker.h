#ifndef RGBD_TRACKER_H
#define RGBD_TRACKER_H

#include <opencv2/opencv.hpp>
#include <Eigen/Core>
#include <boost/shared_ptr.hpp>
#include <boost/iterator/iterator_concepts.hpp>

#include "image_statistics.h"
#include "organized_pointcloud_projector.h"

/* TODO
 * 
 * Export the threshold used to compute the flow mask
 */

class RGBDTracker
{
public:
  RGBDTracker();
  virtual ~RGBDTracker();
  
  void setSizeScaleFactor( double value ) { size_scale_ = value; updateCameraMatrix(); resetData(); };
  void setDepthScaleFactor( double value ) { depth_scale_ = value; resetData(); };
  void setImageSampleStep( int value ) { sample_step_ = value; resetData(); };
  void setCameraIntrinsicParameters( double fx, double fy, double cx, double cy )
  {
    fx_ = fx; fy_ = fy; cx_ = cx; cy_ = cy;
    updateCameraMatrix(); 
    resetData();
  };
  
  double getSizeScaleFactor() const { return size_scale_; };
  double getDepthScaleFactor() const { return depth_scale_; };
  int getImageSampleStep() const { return sample_step_; };
  double getCameraFocalX() const { return fx_; };
  double getCameraFocalY() const { return fy_; };
  double getCameraCenterX() const { return cx_; };
  double getCameraCenterY() const { return cy_; };
  
  void setReferenceData( const cv::Mat &rgb_img, const cv::Mat &depth );
  void setCurrentData( const cv::Mat &rgb_img, const cv::Mat &depth );
  void appendData( const cv::Mat &rgb_img, const cv::Mat &depth );
  void setPriorTransormation( Eigen::Matrix4d &g_mat );

  const typename pcl::PointCloud< pcl::PointXYZRGB >::Ptr getReferencePCLCloud() const;  
  const typename pcl::PointCloud< pcl::PointXYZRGB >::Ptr getCurrentPCLCloud() const;  
    
  void track( bool use_prev_transformation = false );
  
  Eigen::Matrix4d getTransormation();
  
private:
  
  void updateCameraMatrix();
  void resetData();
  void convertData( const cv::Mat &src_rgb_img, const cv::Mat &src_depth, 
                    cv::Mat &dest_rgb_img, cv::Mat &dest_depth );
  void computeInitialGuess( const cv::Mat &flow, const cv::Mat &cloud, 
                            const cv::Mat &mask );
  void correctPointsDepths( const cv::Mat &flow, const cv::Mat &src_cloud, 
                            cv::Mat &dst_cloud, const cv::Mat &mask );
  double size_scale_;
  double depth_scale_;
  int sample_step_;
  double fx_, fy_, cx_, cy_;
  
  Eigen::Matrix3d camera_matrix_;

  cv::Mat ref_img_, cur_img_;
  cv::Mat ref_depth_, cur_depth_;
  
  boost::shared_ptr< cv_ext::ImageStatistics > ref_img_stats_ptr_, cur_img_stats_ptr_;
  boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > 
    ref_cloud_proj_ptr_, cur_cloud_proj_ptr_;

  bool data_changed_, prior_set_;
  cv::Mat1d r_vec_, t_vec_;
};

#endif // RGBD_TRACKER_H
