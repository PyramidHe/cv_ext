#include "rgbd_optimizer.h"

#include "cv_debug.h"
#include "cv_conversions.h"

RGBDOptimizer::RGBDOptimizer( cv::Vec3d r_vec, cv::Vec3d t_vec ) : 
  BasicOptimizer(), r_vec_(r_vec), t_vec_(t_vec)
{

}

RGBDOptimizer::~RGBDOptimizer()
{

}

#define USE_INCREMENT 0

void RGBDOptimizer::paramsFromArray( const double *input_params )
{  


#if USE_INCREMENT
    cv::Vec3d r,t;
    
  r[0] = input_params[0];
  r[1] = input_params[1];
  r[2] = input_params[2];
  
  t[0] = input_params[3];
  t[1] = input_params[4];
  t[2] = input_params[5];
  
  //std::cout<<"r : "<<r<<" t "<<t<<std::endl;
  
  Eigen::Matrix4d g, dg;
  cv_conv::exp2TransfMat<double>(r_vec_, t_vec_, g);
  cv_conv::exp2TransfMat<double>(r, t, dg);
  g = g*dg;
  cv_conv::transfMat2Exp<double>(g,r_vec_, t_vec_);
  
#else
  
  r_vec_[0] = input_params[0];
  r_vec_[1] = input_params[1];
  r_vec_[2] = input_params[2];
  
  t_vec_[0] = input_params[3];
  t_vec_[1] = input_params[4];
  t_vec_[2] = input_params[5];
  
  //std::cout<<"r : "<<r_vec_<<" t "<<t_vec_<<std::endl;
#endif
}
void RGBDOptimizer::paramsToArray( double *output_params ) const
{

#if USE_INCREMENT
  output_params[0] = 0.0;
  output_params[1] = 0.0;
  output_params[2] = 0.0;

  output_params[3] = 0.0;
  output_params[4] = 0.0;
  output_params[5] = 0.0;
#else
  output_params[0] = r_vec_[0];
  output_params[1] = r_vec_[1];
  output_params[2] = r_vec_[2];

  output_params[3] = t_vec_[0];
  output_params[4] = t_vec_[1];
  output_params[5] = t_vec_[2];

#endif  
}

void RGBDOptimizer::computeResidualas( double *errors ) 
{
  //std::cout<<"r : "<<r_vec_<<" t "<<t_vec_<<std::endl;
  Eigen::Matrix4d g_mat;
  cv_conv::exp2TransfMat<double>(r_vec_, t_vec_, g_mat);
  boost::shared_ptr< std::vector<cv::Point2f> > coords_ptr = 
    ref_cloud_projector_ptr_->projectCloud(g_mat);
    
  boost::shared_ptr< std::vector<float> > cur_intensities_ptr_ = 
    cur_img_stats_ptr_->getIntensities( *coords_ptr/*, ImageStatistics::NEAREST_NEIGHBOR*/ );
    
//   boost::shared_ptr< std::vector<float> > cur_grad_dir_ptr_ = 
//     cur_stats_ptr_->getGradientDirections( *coords_ptr );
//     
//   boost::shared_ptr< std::vector<float> > cur_grad_mag_ptr_ = 
//     cur_stats_ptr_->getGradientMagnitudes( *coords_ptr, ImageStatistics::BICUBIC );
    


  // TODO OPTIMIZE HERE!
  std::vector<float> &ref_intensities = *ref_intensities_ptr_;
  //std::vector<float> &ref_grad_dir = *ref_grad_dir_ptr_;
  std::vector<float> &ref_grad_mag = *ref_grad_mag_ptr_;
  //std::vector<float> &ref_eigen_mags = *ref_eigen_mag_ptr_;
  std::vector<float> &cur_intensities = *cur_intensities_ptr_;
  //std::vector<float> &cur_grad_dir = *cur_grad_dir_ptr_;
  //std::vector<float> &cur_grad_mag = *cur_grad_mag_ptr_;
  
  int err_size = ref_intensities.size();
  double tot_err = 0.0;
  for(int i = 0; i< err_size; i++)
  {
    //double correlaion = double(cur_grad_mag[i] * ref_grad_mag[i]);
    errors[i] = double((ref_intensities[i] - cur_intensities[i]));
    tot_err += errors[i]*errors[i];
  }
  
//   for(int i = err_size1; i< err_size2; i++)
//   {
//     errors[i] = fabs(double(/*ref_eigen_mags[i]**/(cur_grad_dir[i] - ref_grad_dir[i])));
//     tot_err += errors[i]*errors[i];
//   }
 
// std::cout<<"tot_err : "<<sqrt(tot_err/err_size)<<std::endl;
//   cv::Mat debug_img = cv::Mat(ref_mask_.rows, ref_mask_.cols, cv::DataType<uchar>::type, cvScalarAll(0) );
//   
//   for(int i = 0; i< err_size; i++)
//   {
//     cv::Point2f pix = coords_ptr->at(i);
//     int x = round(pix.x), y = round(pix.y);
//     if( x >= 0 && y >= 0 && x < ref_mask_.cols && y < ref_mask_.rows )
//       debug_img.at<uchar> ( y, x ) = uchar(fabs(errors[i]));
//   }
//   cv_debug::showDebugImage(debug_img,"residuals", false);
 
}

void RGBDOptimizer::debugView( std::string win_name )
{
  Eigen::Matrix4d g_mat;
  cv_conv::exp2TransfMat<double>(r_vec_, t_vec_, g_mat );
  
  boost::shared_ptr< std::vector<cv::Point2f> > coords_ptr = 
    ref_cloud_projector_ptr_->projectCloud(g_mat);
    
  boost::shared_ptr< std::vector<float> > cur_intensities_ptr_ = 
    cur_img_stats_ptr_->getIntensities( *coords_ptr );

//   boost::shared_ptr< std::vector<float> > cur_grad_mag_ptr_ = 
//     cur_stats_ptr_->getGradientMagnitudes( *coords_ptr );
    
  std::vector<float> &ref_intensities = *ref_intensities_ptr_;
  std::vector<float> &cur_intensities = *cur_intensities_ptr_;
//   std::vector<float> &ref_grad_mag = *ref_grad_mag_ptr_;
//   std::vector<float> &cur_grad_mag = *cur_grad_mag_ptr_;
  std::vector<float> errors;
  
  int err_size = ref_intensities.size();//, err_size2 = ref_grad_dir.size();
  errors.resize(err_size);
  double tot_err = 0.0, max_error = 0.0;
  for(int i = 0; i< err_size; i++)
  {
    if( true && cur_intensities[i] >= 0)
    {
      errors[i] = double(/*ref_eigen_mags[i]**/(cur_intensities[i] - ref_intensities[i]));
      if( errors[i] > max_error)
        max_error = errors[i];
      //printf("cur: %f ref: %f err: %f\n",cur_intensities[i], ref_intensities[i], errors[i]);
      tot_err += errors[i]*errors[i];
    }
    else
      errors[i] = 0.0;
  }
//   for(int i = err_size1; i< err_size2; i++)
//   {
//     errors[i] = fabs(double(/*ref_eigen_mags[i]**/(cur_grad_dir[i] - ref_grad_dir[i])));
//     tot_err += errors[i]*errors[i];
//   }
 
  std::cout<<"err_size : "<<err_size<<std::endl
           <<"mean_err : "<<sqrt(tot_err/err_size)<<std::endl
           <<"max_error : "<<max_error<<std::endl;

  cv::Mat debug_img = cv::Mat(ref_mask_.rows, ref_mask_.cols, cv::DataType<uchar>::type, cvScalarAll(0) );
  
  for(int i = 0; i< err_size; i++)
  {
    cv::Point2f pix = coords_ptr->at(i);
    int x = round(pix.x), y = round(pix.y);
    if( x >= 0 && y >= 0 && x < ref_mask_.cols && y < ref_mask_.rows )
      debug_img.at<uchar> ( y, x ) = uchar(fabs(errors[i]));
  }
  cv_debug::showDebugImage(debug_img, win_name, false, 10 );
  
}