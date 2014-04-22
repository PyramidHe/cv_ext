#ifndef CV_CALIB_EXTENSIONS_H
#define CV_CALIB_EXTENSIONS_H

#include <omp.h>
#include <stdexcept>
#include <opencv2/opencv.hpp>

/** TODO
 * 
 * projectPoints : test  with distorsion coefficients!
 */

namespace cv_ext
{
  template < typename T > void projectPoints( const std::vector< cv::Point3_<T> > &scene_pts, 
                                              std::vector< cv::Point_<T> > &img_pts,
                                              const cv::Mat &r_vec_, const cv::Mat &t_vec_,
                                              const cv::Mat &camera_matrix_,
                                              const cv::Mat &dist_coeff_ = cv::Mat(), 
                                              bool check_occlusions_ = false,
                                              int max_width_ = 0, max_height_ = 0)
  {
    if( camera_matrix_.channels() != 1 || 
        camera_matrix_.rows != 3 || camera_matrix_.cols != 3 || 
        r_vec_.channels() != 1 || r_vec_.rows != 3 || r_vec_.cols != 1 || 
        t_vec_.channels() != 1 || t_vec_.rows != 3 || t_vec_.cols != 1 || 
        ( !dist_coeff_.empty() && (dist_coeff_.channels() != 1 ||
          dist_coeff_.rows < 4 || dist_coeff_.rows != 1 )))
      throw std::invalid_argument("Unsopported arguments");
    
    cv::Mat_<double>tmp_r_vec(r_vec_), r_mat, t(t_vec_);
    cv::Rodrigues(tmp_r_vec, r_mat );
      
    int pts_size = scene_pts.size();
    img_pts.resize(pts_size);
    double r_mat_00 = r_mat(0,0), r_mat_01 = r_mat(0,1), r_mat_02 = r_mat(0,2),
           r_mat_10 = r_mat(1,0), r_mat_11 = r_mat(1,1), r_mat_12 = r_mat(1,2),
           r_mat_20 = r_mat(2,0), r_mat_21 = r_mat(2,1), r_mat_22 = r_mat(2,2);
    double t_0 = t(0,0), t_1 = t(1,0), t_2 = t(2,0);
    
    cv::Mat_<double>cam_mat(camera_matrix_);
    double fx = cam_mat(0,0), fy = cam_mat(1,1),
           cx = cam_mat(0,2), cy = cam_mat(1,2);
    


    if(!dist_coeff_.empty())
    {
      cv::Mat_<double>dist_coeff(dist_coeff_);

    double dist_k_0 = dist_coeff(0,0), dist_k_1 = dist_coeff(1,0), 
           dist_k_2 = 0.0f, dist_k_3 = 0.0f, dist_k_4 = 0.0f, dist_k_5 = 0.0f, 
           dist_px = dist_coeff(2,0), dist_py = dist_coeff(3,0);
    if( dist_coeff.rows > 4 )
      dist_k_2 = dist_coeff(4,0);
    if( dist_coeff.rows > 5 )
      dist_k_3 = dist_coeff(5,0);
    if( dist_coeff.rows > 6 )
      dist_k_4 = dist_coeff(6,0);
    if( dist_coeff.rows > 7 )
      dist_k_5 = dist_coeff(7,0);
    
      #pragma omp parallel for
      for( int i = 0; i < pts_size; i++)
      {
        const cv::Point3f &scene_pt = scene_pts[i];
        double x = r_mat_00*scene_pt.x + r_mat_01*scene_pt.y + r_mat_02*scene_pt.z + t_0,
               y = r_mat_10*scene_pt.x + r_mat_11*scene_pt.y + r_mat_12*scene_pt.z + t_1,
               z = r_mat_20*scene_pt.x + r_mat_21*scene_pt.y + r_mat_22*scene_pt.z + t_2;
              
        if( z == 0 )
        {
          img_pts[i] = cv::Point2f( -1, -1 );
          continue;
        }
        x /= z; y /= z;
        
        double x2_x = x * x, x2_y = y * y,
               xyd, r2, r4, r6, kr, h_kr, delta_x, delta_y, xd, yd;
              
        r2 = x2_x + x2_y;
        r6 = r2 * ( r4 = r2 * r2 );
        
        kr = 1.0f + dist_k_0 * r2 + dist_k_1 * r4 + dist_k_2 * r6;
        h_kr = 1.0f/(1 + dist_k_3*r2 + dist_k_4*r4 + dist_k_5*r6);
        xyd = 2 * x * y;
        
        delta_x = xyd * dist_px + dist_py * ( r2 + 2 * x2_x );
        delta_y = xyd * dist_py + dist_px * ( r2 + 2 * x2_y );
    
        xd = x * kr * h_kr + delta_x, yd = y * kr + delta_y;
        
        img_pts[i] = cv::Point2f(xd * fx + cx, yd * fy + cy);
      }
    }
    else
    {
      #pragma omp parallel for
      for( int i = 0; i < pts_size; i++)
      {
        const cv::Point3f &scene_pt = scene_pts[i];
        double x = r_mat_00*scene_pt.x + r_mat_01*scene_pt.y + r_mat_02*scene_pt.z + t_0,
               y = r_mat_10*scene_pt.x + r_mat_11*scene_pt.y + r_mat_12*scene_pt.z + t_1,
               z = r_mat_20*scene_pt.x + r_mat_21*scene_pt.y + r_mat_22*scene_pt.z + t_2;
              
        if( z == 0 )
        {
          img_pts[i] = cv::Point2f( -1, -1 );
          continue;
        }
        x /= z; y /= z;
                
        img_pts[i] = cv::Point2f(x * fx + cx, y * fy + cy);
      }
    } 
  };
};

#endif // CV_CALIB_EXTENSIONS_H


