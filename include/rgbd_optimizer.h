#ifndef RGBD_OPTIMIZER_H
#define RGBD_OPTIMIZER_H

#include "basic_optimizer.h"
#include "image_statistics.h"
#include "organized_pointcloud_projector.h"

class RGBDOptimizer : public BasicOptimizer
{

public:
  RGBDOptimizer( cv::Vec3f r_vec = cv::Vec3f(0,0,0), cv::Vec3f t_vec = cv::Vec3f(0,0,0) );
  virtual ~RGBDOptimizer();
  
  void setStatistics( boost::shared_ptr< ImageStatistics > &ref_stats_ptr,
                      boost::shared_ptr< ImageStatistics > &cur_stats_ptr,
                      boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > &pcp_ptr )
  {
    ref_stats_ptr_ = ref_stats_ptr;
    cur_stats_ptr_ = cur_stats_ptr;
    pcp_ptr_ = pcp_ptr; 
    ref_mask_ = pcp_ptr_->getDepthMask();
    ref_intensities_ptr_ = ref_stats_ptr_->getIntensities( ref_mask_ );
    ref_grad_dir_ptr_ = ref_stats_ptr_->getGradientDirections( ref_mask_ );
    ref_grad_mag_ptr_ = ref_stats_ptr_->getGradientMagnitudes( ref_mask_ );
    ref_eigen_mag_ptr_ = ref_stats_ptr_->getEigenMagnitudes( ref_mask_ );
  };
  
  void setParams( cv::Vec3f &r_vec, cv::Vec3f &t_vec  )
  {
    r_vec_ = r_vec;
    t_vec_ = t_vec;
  };
  
  void getParams( cv::Vec3f &r_vec, cv::Vec3f &t_vec  )
  {
    r_vec = r_vec_;
    t_vec = t_vec_;
  };
  void debugView( std::string win_name = "residuals" );

protected:
  
  virtual int getNumParams() const { return 6; };
  virtual int getDataSize() const { return ref_intensities_ptr_->size(); };
  virtual void paramsFromArray( const double *input_params );
  virtual void paramsToArray( double *output_params );
  virtual void computeResidualas( double *errors );
  
private:
  
  boost::shared_ptr< ImageStatistics > ref_stats_ptr_, cur_stats_ptr_;
  boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > pcp_ptr_;
  
  cv::Vec3f r_vec_;
  cv::Vec3f t_vec_; 
  
  cv::Mat ref_mask_;
  boost::shared_ptr< std::vector<float> > ref_intensities_ptr_;
  boost::shared_ptr< std::vector<float> > ref_grad_dir_ptr_;
  boost::shared_ptr< std::vector<float> > ref_grad_mag_ptr_;
  boost::shared_ptr< std::vector<float> > ref_eigen_mag_ptr_;
};

#endif // RGBD_OPTIMIZER_H
