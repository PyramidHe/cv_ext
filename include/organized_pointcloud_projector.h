#ifndef ORGANIZED_POINTCLOUD_PROJECTOR_H
#define ORGANIZED_POINTCLOUD_PROJECTOR_H

#include <pcl/common/common_headers.h>
#include <opencv2/opencv.hpp>

#include "conversions.h"
#include "scene_projector.h"
#include "debug_tools.h"

/** TODO
 * 
 * projectCloud : Deals with occlusions
 */

template < typename T > class OrganizedPointCloudProjector
{
public:
  
  virtual ~OrganizedPointCloudProjector(){};
    
  static boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZ> > 
    createFromDepth( const cv::Mat &depth_img, const Eigen::Matrix3d &camera_matrix = Eigen::Matrix3d::Identity(),
                     float min_depth = 0.01f, float max_depth = std::numeric_limits<float>::max() )
  {
    if( depth_img.depth() != cv::DataType<float>::type || depth_img.channels() != 1 ||
        !depth_img.rows || !depth_img.cols )
      throw std::invalid_argument("Invalid depth image");
  
    return boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZ > > 
      ( new OrganizedPointCloudProjector< pcl::PointXYZ > ( depth_img, cv::Mat(), camera_matrix, 
                                                            min_depth, max_depth ) );
  };
  
  static boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > 
    createFromDepth( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                     const Eigen::Matrix3d &camera_matrix = Eigen::Matrix3d::Identity(),
                     float min_depth = 0.01f, float max_depth = std::numeric_limits<float>::max() )
  {
    if( depth_img.depth() != cv::DataType<float>::type || depth_img.channels() != 1 ||
        !depth_img.rows || !depth_img.cols ||
        rgb_img.depth() != cv::DataType<uchar>::type || rgb_img.channels() != 3 ||
        rgb_img.rows != depth_img.rows || rgb_img.cols != depth_img.cols )
      throw std::invalid_argument("Invalid input images");
    
    return boost::shared_ptr< OrganizedPointCloudProjector< pcl::PointXYZRGB > > 
      ( new OrganizedPointCloudProjector< pcl::PointXYZRGB > ( depth_img, rgb_img, camera_matrix, 
                                                               min_depth, max_depth ) );
  };
  
  const cv::Mat & getOrganizedOpenCvCloud() const { return org_opencv_cloud_mat_; };
  const cv::Mat & getDepthMask() const {return depth_mask_; };

  const typename pcl::PointCloud< T >::Ptr getUnorganizedPCLCloud() const { return unorg_pcl_cloud_ptr_; };  
  const std::vector<cv::Point3f> & getUnorganizedOpenCvCloud() const{ return unorg_opencv_cloud_vec_; };  
  
  boost::shared_ptr< std::vector<cv::Point2f> > projectCloud( const Eigen::Matrix4d &transformation,
                                                              bool discard_occlusions = false, 
                                                              unsigned int sample_step = 1,
                                                              const cv::Mat &cloud_mask = cv::Mat() ) const;
  
private:
  
  OrganizedPointCloudProjector( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                       const Eigen::Matrix3d &camera_matrix,
                       float min_depth, float max_depth )
  : cam_mat_(camera_matrix), min_depth_(min_depth), max_depth_(max_depth)
  {
    t_mat_.setIdentity();
    t_mat_.block<3, 3>(0, 0) = (camera_matrix.cast<float>()).inverse();
  
    depth2PointCloud( depth_img, rgb_img, unorg_pcl_cloud_ptr_ );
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
  
  cv::Mat org_opencv_cloud_mat_;
  cv::Mat depth_mask_;
  
  typename pcl::PointCloud< T >::Ptr unorg_pcl_cloud_ptr_;
  std::vector<cv::Point3f> unorg_opencv_cloud_vec_; 

  Eigen::Matrix4f t_mat_;
  Eigen::Matrix3d cam_mat_;
  
  float min_depth_, max_depth_;
};

template< typename T > void OrganizedPointCloudProjector<T> :: 
  depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img,
                    pcl::PointCloud< pcl::PointXYZ >::Ptr &pc_ptr )
{
  pc_ptr = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
  std::vector<pcl::PointXYZ, Eigen::aligned_allocator<pcl::PointXYZ> > &pcl_points_vec = unorg_pcl_cloud_ptr_->points;
  
  org_opencv_cloud_mat_ = cv::Mat(depth_img.rows, depth_img.cols, cv::DataType<cv::Point3f>::type );
  depth_mask_ = cv::Mat(depth_img.rows, depth_img.cols, cv::DataType<uchar>::type );
  
  pcl_points_vec.resize( depth_img.total() );
  unorg_opencv_cloud_vec_.resize( depth_img.total() );
  
  int i_pt = 0;
  for (int y = 0; y < depth_img.rows; y++)
  {
    const float *depth = depth_img.ptr<float>(y);
    cv::Point3f *organized_cloud = org_opencv_cloud_mat_.ptr<cv::Point3f>(y);
    uchar *mask = depth_mask_.ptr<uchar>(y);
    
    for (int x = 0; x < depth_img.cols; x++, depth++, organized_cloud++, mask++)
    {
      float d = *depth;
      if ( d >= min_depth_ && d <= max_depth_ )
      {
        Eigen::Vector4f point = t_mat_*Eigen::Vector4f(x*d,y*d,d,1.0);
        
        pcl_points_vec[i_pt].x = unorg_opencv_cloud_vec_[i_pt].x = point(0);
        pcl_points_vec[i_pt].y = unorg_opencv_cloud_vec_[i_pt].y = point(1);
        pcl_points_vec[i_pt].z = unorg_opencv_cloud_vec_[i_pt].z = point(2);
        
        *organized_cloud = unorg_opencv_cloud_vec_[i_pt];
        *mask = 255;
        i_pt++;
      }
      else
      {
        *organized_cloud = cv::Point3f(NAN, NAN, NAN );
        *mask = 0;
      }
    }
  }
  
  pcl_points_vec.resize(i_pt);
  unorg_opencv_cloud_vec_.resize(i_pt);
  
  pc_ptr->width = (int) pcl_points_vec.size();
  pc_ptr->height = 1;
}

template< typename T > void OrganizedPointCloudProjector<T> ::
  depth2PointCloud( const cv::Mat &depth_img, const cv::Mat &rgb_img, 
                    pcl::PointCloud< pcl::PointXYZRGB >::Ptr &pc_ptr )
{
  pc_ptr = pcl::PointCloud<pcl::PointXYZRGB>::Ptr(new pcl::PointCloud<pcl::PointXYZRGB>);
  std::vector<pcl::PointXYZRGB, Eigen::aligned_allocator<pcl::PointXYZRGB> >  
    &pcl_points_vec = pc_ptr->points;
  
  org_opencv_cloud_mat_ = cv::Mat(depth_img.rows, depth_img.cols, cv::DataType<cv::Point3f>::type );
  depth_mask_ = cv::Mat(depth_img.rows, depth_img.cols, cv::DataType<uchar>::type );
  
  pcl_points_vec.resize( depth_img.total() );
  unorg_opencv_cloud_vec_.resize( depth_img.total() );
  
  int i_pt = 0;
  for (int y = 0; y < depth_img.rows; y++)
  {
    const float *depth = depth_img.ptr<float>(y);
    cv::Point3f *organized_cloud = org_opencv_cloud_mat_.ptr<cv::Point3f>(y);
    uchar *mask = depth_mask_.ptr<uchar>(y);
    const uchar *bgr = rgb_img.ptr<uchar>(y);
    uchar r, g, b;
    
    for ( int x = 0; x < depth_img.cols; x++, depth++, organized_cloud++, mask++, bgr+=3 )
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

        pcl_points_vec[i_pt].x = unorg_opencv_cloud_vec_[i_pt].x = point(0);
        pcl_points_vec[i_pt].y = unorg_opencv_cloud_vec_[i_pt].y = point(1);
        pcl_points_vec[i_pt].z = unorg_opencv_cloud_vec_[i_pt].z = point(2);
        
        pcl_points_vec[i_pt].rgb = *reinterpret_cast<float*>(&rgb);
        
        *organized_cloud = unorg_opencv_cloud_vec_[i_pt];
        *mask = 255;
        i_pt++;
      }
      else
      {
        *organized_cloud = cv::Point3f(NAN, NAN, NAN );
        *mask = 0;
      }
    }
  }
  
  pcl_points_vec.resize(i_pt);
  unorg_opencv_cloud_vec_.resize(i_pt);
  
  pc_ptr->width = (int) pcl_points_vec.size();
  pc_ptr->height = 1;
};

// template< typename T > boost::shared_ptr< std::vector<cv::Point3f> > 
//   OrganizedPointCloudProjector<T> :: getUnorganizedOpenCvCloud( const cv::Mat &cloud_mask,
//                                                                 int sample_step ) const 
// {
//   if( cloud_mask.depth() != cv::DataType<uchar>::type || cloud_mask.channels() != 1 ||
//       cloud_mask.rows != org_opencv_cloud_mat_.rows || cloud_mask.cols != org_opencv_cloud_mat_.cols )
//     throw std::invalid_argument("Invalid image mask"); 
// 
//   boost::shared_ptr< std::vector<cv::Point3f> > cv_points_ptr( new std::vector<cv::Point3f> );
//   std::vector<cv::Point3f> &cv_points = *(cv_points_ptr.get());
//     
//   cv_points.resize( org_opencv_cloud_mat_.total() );
//   
//   int i_pt = 0;
//   for (int y = 0; y < org_opencv_cloud_mat_.rows; y += sample_step)
//   {
//     cv::Point3f *organized_cloud = org_opencv_cloud_mat_.ptr<cv::Point3f>(y);
//     uchar *mask = cloud_mask.ptr<uchar>(y);
//     
//     for (int x = 0; x < organized_cloud.cols; x += sample_step, 
//                                               organized_cloud += sample_step, 
//                                               mask += sample_step)
//     {
//       if(*mask)
//         cv_points[i_pt++] = *organized_cloud;
//     }
//   }
//   cv_points.resize(i_pt);
//   return cv_points_ptr;
// }

// TODO Deal with occlusions!!!
template< typename T > boost::shared_ptr< std::vector<cv::Point2f> >
  OrganizedPointCloudProjector<T> :: projectCloud( const Eigen::Matrix4d &transformation, 
                                                   bool discard_occlusions,
                                                   unsigned int sample_step,
                                                   const cv::Mat &cloud_mask ) const 
{
  if( !cloud_mask.empty() &&
      ( cloud_mask.depth() != cv::DataType<uchar>::type || cloud_mask.channels() != 1 ||
        cloud_mask.rows != org_opencv_cloud_mat_.rows || cloud_mask.cols != org_opencv_cloud_mat_.cols) )
    throw std::invalid_argument("Invalid image mask"); 
  
  boost::shared_ptr< std::vector<cv::Point2f> > coords_ptr( new std::vector<cv::Point2f> );
  std::vector<cv::Point2f> &coords = *(coords_ptr.get());
  
  cv::Mat1d cv_cam_mat;
  cv_ext::eigen2openCv(cam_mat_, cv_cam_mat);
  cv::Mat r_vec, t_vec;
  cv_ext::transfMat2Exp<double>(transformation, r_vec, t_vec );
  
  cv_ext::SceneProjector<cv::Point3f, cv::Point2f > scene_projector(cv_cam_mat, org_opencv_cloud_mat_.cols, 
                                                                    org_opencv_cloud_mat_.rows );
  scene_projector.setTransformation( r_vec, t_vec );
  
  if( !cloud_mask.empty() )
  {
    std::vector<cv::Point3f> points3d;
      
    points3d.resize( org_opencv_cloud_mat_.total() );
    
    int i_pt = 0;
    for (int y = 0; y < org_opencv_cloud_mat_.rows; y += sample_step)
    {
      const cv::Point3f *organized_cloud_p = org_opencv_cloud_mat_.ptr<cv::Point3f>(y);
      const uchar *mask_p = cloud_mask.ptr<uchar>(y);
      
      for (int x = 0; x < org_opencv_cloud_mat_.cols; x += sample_step, 
                                                      organized_cloud_p += sample_step, 
                                                      mask_p += sample_step)
      {
        if(*mask_p)
          points3d[i_pt++] = *organized_cloud_p;
      }
    }
    points3d.resize(i_pt);
 
    scene_projector.projectPoints( points3d, coords, discard_occlusions );
    // if(discard_occlusions)
    //   cv_debug::showDebugImage(scene_projector.getOcclusionsMask(), "occ mask");
  } 
  else
  {
    scene_projector.projectPoints( unorg_opencv_cloud_vec_, coords, discard_occlusions );
    // if(discard_occlusions)
    //   cv_debug::showDebugImage(scene_projector.getOcclusionsMask(), "occ mask");
  }

  return coords_ptr;
};

#endif // ORGANIZED_POINTCLOUD_PROJECTOR_H
