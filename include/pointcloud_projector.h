#ifndef POINTCLOUD_PROJECTOR_H
#define POINTCLOUD_PROJECTOR_H

#include <pcl/common/common_headers.h>
#include <opencv2/opencv.hpp>

template < typename T > class PointCloudProjector
{
public:
  
  virtual ~PointCloudProjector(){};
    
  static boost::shared_ptr< PointCloudProjector< pcl::PointXYZ> > 
    createFromDepth( const cv::Mat &depth_img, const Eigen::Matrix3f &camera_matrix = Eigen::Matrix3f::Identity(),
                     float min_depth = 0.01f, float max_depth = std::numeric_limits<float>::max() )
  {
    if( depth_img.depth() != CV_32F || depth_img.channels() != 1 ||
        !depth_img.rows || !depth_img.cols )
      throw std::invalid_argument("Invalid image mask");
  
    return boost::shared_ptr< PointCloudProjector< pcl::PointXYZ > > 
      ( new PointCloudProjector< pcl::PointXYZ > ( depth_img, cv::Mat(), camera_matrix, min_depth, max_depth ) );
  };
  
  static boost::shared_ptr< PointCloudProjector< pcl::PointXYZRGB > > 
    createFromDepth( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                     const Eigen::Matrix3f &camera_matrix = Eigen::Matrix3f::Identity(),
                     float min_depth = 0.01f, float max_depth = std::numeric_limits<float>::max() )
  {
    if( depth_img.depth() != CV_32F || depth_img.channels() != 1 ||
        !depth_img.rows || !depth_img.cols ||
        rgb_img.depth() != CV_8U || rgb_img.channels() != 3 ||
        rgb_img.rows != depth_img.rows || rgb_img.cols != depth_img.cols )
      throw std::invalid_argument("Invalid image mask");
    
    return boost::shared_ptr< PointCloudProjector< pcl::PointXYZRGB > > 
      ( new PointCloudProjector< pcl::PointXYZRGB > ( depth_img, rgb_img, 
                                                      camera_matrix, min_depth, max_depth ) );
  };
  
  const typename pcl::PointCloud< T >::Ptr getPCLCloud() const { return pc_ptr_; };
  // WARNING debug_code
  const std::vector<cv::Point3f>& getCloud() const { return cv_points_vec_; };
  
  const cv::Mat getDepthMask() const {return depth_mask_; };
  boost::shared_ptr< std::vector<cv::Point2f> > projectCloud( cv::Vec3f r_vec, cv::Vec3f t_vec );
  
  
private:
  
  PointCloudProjector( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                       const Eigen::Matrix3f &camera_matrix,
                       float min_depth, float max_depth )
  : cam_mat_(camera_matrix), min_depth_(min_depth), max_depth_(max_depth)
  {
    t_mat_.setIdentity();
    t_mat_.block<3, 3>(0, 0) = camera_matrix.inverse();
  
    depth2PointCloud( depth_img, rgb_img, pc_ptr_ );
  };
  
//   void depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
//                          pcl::PointCloud< T >::Ptr &pc_ptr )
//   {
//     throw std::runtime_error("Unsopported cloud");
//   };
  
  void depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                         pcl::PointCloud< pcl::PointXYZ >::Ptr &pc_ptr );
  void depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                         pcl::PointCloud< pcl::PointXYZRGB >::Ptr &pc_ptr );
  
  
  typename pcl::PointCloud< T >::Ptr pc_ptr_;
  std::vector<cv::Point3f> cv_points_vec_;
  cv::Mat depth_mask_;
  
  Eigen::Matrix4f t_mat_;
  
  Eigen::Matrix3f cam_mat_;
  float min_depth_, max_depth_;
};

template< typename T > void PointCloudProjector<T> :: 
  depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img,
                    pcl::PointCloud< pcl::PointXYZ >::Ptr &pc_ptr )
{
  pc_ptr = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
  std::vector<pcl::PointXYZ, Eigen::aligned_allocator<pcl::PointXYZ> > &pcl_points_vec = pc_ptr_->points;
  
  depth_mask_ = cv::Mat(depth_img.rows, depth_img.cols, CV_8UC1 );
  
  pcl_points_vec.resize( depth_img.total() );
  cv_points_vec_.resize( depth_img.total() );
  
  int i_pt = 0;
  for (int y = 0; y < depth_img.rows; y++)
  {
    const float *depth = depth_img.ptr<float>(y);
    uchar *mask = depth_mask_.ptr<uchar>(y);
    
    for (int x = 0; x < depth_img.cols; x++, depth++, mask++)
    {
      float d = *depth;
      if ( d >= min_depth_ && d <= max_depth_ )
      {
        Eigen::Vector4f point = t_mat_*Eigen::Vector4f(x*d,y*d,d,1.0);
        pcl_points_vec[i_pt].x = cv_points_vec_[i_pt].x = point(0);
        pcl_points_vec[i_pt].y = cv_points_vec_[i_pt].y = point(1);
        pcl_points_vec[i_pt++].z = cv_points_vec_[i_pt].z = point(2);
        
        *mask = 255;
      }
      else
        *mask = 0;
    }
  }
  
  pcl_points_vec.resize(i_pt);
  cv_points_vec_.resize(i_pt);
  
  pc_ptr->width = (int) pcl_points_vec.size();
  pc_ptr->height = 1;
}

template< typename T > void PointCloudProjector<T> ::
  depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                    pcl::PointCloud< pcl::PointXYZRGB >::Ptr &pc_ptr )
{
  pc_ptr = pcl::PointCloud<pcl::PointXYZRGB>::Ptr(new pcl::PointCloud<pcl::PointXYZRGB>);
  std::vector<pcl::PointXYZRGB, Eigen::aligned_allocator<pcl::PointXYZRGB> >  &pcl_points_vec = pc_ptr->points;
  
  depth_mask_ = cv::Mat(depth_img.rows, depth_img.cols, CV_8UC1 );
  
  pcl_points_vec.resize( depth_img.total() );
  cv_points_vec_.resize( depth_img.total() );
  
  int i_pt = 0;
  for (int y = 0; y < depth_img.rows; y++)
  {
    const float *depth = depth_img.ptr<float>(y);
    uchar *mask = depth_mask_.ptr<uchar>(y);
    const uchar *bgr = rgb_img.ptr<uchar>(y);
    uchar r, g, b;
    for ( int x = 0; x < depth_img.cols; x++, depth++, mask++, bgr+=3 )
    {
      float d = *depth;
      if ( d >= min_depth_ && d <= max_depth_ )
      {
        Eigen::Vector4f point = t_mat_*Eigen::Vector4f(x*d,y*d,d,1.0);
        
        b = bgr[0];
        g = bgr[1];
        r = bgr[2];
        
        uint32_t rgb = (static_cast<uint32_t>(r) << 16 |
                        static_cast<uint32_t>(g) << 8 | 
                        static_cast<uint32_t>(b));

        pcl_points_vec[i_pt].x = cv_points_vec_[i_pt].x = point(0);
        pcl_points_vec[i_pt].y = cv_points_vec_[i_pt].y = point(1);
        pcl_points_vec[i_pt].z = cv_points_vec_[i_pt].z = point(2);
        
        pcl_points_vec[i_pt++].rgb = *reinterpret_cast<float*>(&rgb);
        
        *mask = 255;
      }
      else
        *mask = 0;
    }
  }
  
  pcl_points_vec.resize(i_pt);
  cv_points_vec_.resize(i_pt);
  
  pc_ptr->width = (int) pcl_points_vec.size();
  pc_ptr->height = 1;
};

template< typename T > boost::shared_ptr< std::vector<cv::Point2f> >
  PointCloudProjector<T> ::projectCloud(  cv::Vec3f r_vec, cv::Vec3f t_vec )
{
  boost::shared_ptr< std::vector<cv::Point2f> > coords_ptr( new std::vector<cv::Point2f>);
  std::vector<cv::Point2f> &coords = *(coords_ptr.get());
  
  cv::Mat_<float> cv_cam_mat(3,3);
  for(int r = 0; r < 3; r++)
    for(int c = 0; c < 3; c++)
      cv_cam_mat(r,c) = cam_mat_(r,c);
  
  cv::projectPoints( cv_points_vec_, r_vec, t_vec, cv_cam_mat, cv::Mat(), coords );
  
  return coords_ptr;
}

#endif // POINTCLOUD_PROJECTOR_H
