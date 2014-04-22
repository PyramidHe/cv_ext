#ifndef RGBD_OPTIMIZER_H
#define RGBD_OPTIMIZER_H

#include "basic_optimizer.h"
#include "image_statistics.h"
#include "organized_pointcloud_projector.h"

/** TODO
 * 
 * Check if the stats has been set
 */
class RGBDOptimizer : public BasicOptimizer
{

public:
  RGBDOptimizer( cv::Vec3d r_vec = cv::Vec3d(0,0,0), cv::Vec3d t_vec = cv::Vec3d(0,0,0) );
  virtual ~RGBDOptimizer();
  
  void setStatistics( boost::shared_ptr< cv_ext::ImageStatistics > &ref_stats_ptr,
                      boost::shared_ptr< cv_ext::ImageStatistics > &cur_stats_ptr,
                      boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > &ref_proj_ptr )
  {
    ref_img_stats_ptr_ = ref_stats_ptr;
    cur_img_stats_ptr_ = cur_stats_ptr;
    ref_cloud_projector_ptr_ = ref_proj_ptr; 
    ref_mask_ = ref_cloud_projector_ptr_->getDepthMask();
    ref_intensities_ptr_ = ref_img_stats_ptr_->getIntensities( ref_mask_ );
    //ref_grad_dir_ptr_ = ref_stats_ptr_->getGradientDirections( ref_mask_ );
    ref_grad_mag_ptr_ = ref_img_stats_ptr_->getGradientMagnitudes( ref_mask_ );
    //ref_eigen_mag_ptr_ = ref_stats_ptr_->getEigenMagnitudes( ref_mask_ );
  };
  
  void setParams( cv::Vec3d &r_vec, cv::Vec3d &t_vec  )
  {
    r_vec_ = r_vec;
    t_vec_ = t_vec;
  };
  
  void getParams( cv::Vec3d &r_vec, cv::Vec3d &t_vec  )
  {
    r_vec = r_vec_;
    t_vec = t_vec_;
  };
  
  void setParams( cv::Mat1d &r_vec, cv::Mat1d &t_vec  )
  {
    if( r_vec.rows != 3 || t_vec.rows != 3 ||
        r_vec.cols != 1 || t_vec.cols != 1)
      throw std::invalid_argument("Input matrix wrong size");
    
    r_vec_[0] = r_vec(0,0); r_vec_[1] = r_vec(1,0); r_vec_[2] = r_vec(2,0);
    t_vec_[0] = t_vec(0,0); t_vec_[1] = t_vec(1,0); t_vec_[2] = t_vec(2,0);
  };
  
  void getParams( cv::Mat1d &r_vec, cv::Mat1d &t_vec  )
  {
    r_vec = cv::Mat1d(r_vec_);
    t_vec = cv::Mat1d(t_vec_);
  };
  
  void debugView( std::string win_name = "residuals" );

protected:
  
  virtual int getNumParams() const { return 6; };
  virtual int getDataSize() const { return ref_intensities_ptr_->size(); };
  virtual void paramsFromArray( const double *input_params );
  virtual void paramsToArray( double *output_params ) const;
  virtual void computeResidualas( double *errors );
  
private:
  
  boost::shared_ptr< cv_ext::ImageStatistics > ref_img_stats_ptr_, cur_img_stats_ptr_;
  boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > ref_cloud_projector_ptr_;
  
  cv::Vec3d r_vec_, t_vec_; 
  
  cv::Mat ref_mask_;
  boost::shared_ptr< std::vector<float> > ref_intensities_ptr_;
  boost::shared_ptr< std::vector<float> > ref_grad_dir_ptr_;
  boost::shared_ptr< std::vector<float> > ref_grad_mag_ptr_;
  boost::shared_ptr< std::vector<float> > ref_eigen_mag_ptr_;
};

#endif // RGBD_OPTIMIZER_H
