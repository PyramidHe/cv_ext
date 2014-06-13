#include <iostream>
#include <vector>
#include <cmath>
#include <climits>
#include <opencv2/opencv.hpp>
#include "ceres/ceres.h"

#include "debug_tools.h"
#include "simple_timer.h"
#include "scene_projector.h"
#include "interpolations.h"
#include "drawing_functions.h"
#include "raster_object_model.h"

extern "C"
{
#include "lsd.h"
}


struct ChamferResidual
{
  ChamferResidual( const cv_ext::CameraIntrinsicParameters &i_params, 
                   const std::vector<cv::Mat> &chamfer_map,
                   const cv::Point3f &model_pt ) : 
      i_params_(i_params),
      chamfer_map_(chamfer_map)
  { 
    model_pt_[0] = model_pt.x;
    model_pt_[1] = model_pt.y;
    model_pt_[2] = model_pt.z;
  }

  template <typename _T>
  bool operator()(const _T* const pos, const _T* const const_pos, _T* residuals) const 
  {
    const _T r_vec[3] = { const_pos[1], const_pos[2], pos[2] }, t_vec[3] = { pos[0], pos[1], const_pos[0] };
    
    _T model_pt[3] = { _T(model_pt_[0]), _T(model_pt_[1]), _T(model_pt_[2]) };
    _T proj_pt[2];
    _T depth;
    
    cv_ext::PointProjector< _T, cv_ext::ANGLE_AXIS >::project( i_params_, r_vec, t_vec, model_pt, proj_pt, depth);
    
    int res_size = chamfer_map_.size();
    if( proj_pt[0] < _T(0) )
    {
      for(int i = 0; i < res_size; i++)
	residuals[i] = _T(0);
//       std::cout<<"failed!"<<std::endl;
      return false;
    }

    
    _T x = proj_pt[0], y = proj_pt[1];
//     std::cout<<"x : "<<x<<" y : "<<y<<" residual : ";
    for(int i = 0; i < res_size; i++)
      residuals[i] = cv_ext::bilinearInterp<float, _T>( chamfer_map_[i], x, y );
//     std::cout<<residuals[0]<<std::endl;
    return true;
  }

  static ceres::CostFunction* Create( const cv_ext::CameraIntrinsicParameters &i_params, 
                                      const std::vector<cv::Mat> &chamfer_map,
                                      const cv::Point3f &model_pt) {
    return (new ceres::AutoDiffCostFunction<ChamferResidual, ceres::DYNAMIC, 3, 3 >( 
                        new ChamferResidual(i_params, chamfer_map, model_pt), chamfer_map.size()));
  }
  
  const cv_ext::CameraIntrinsicParameters &i_params_;
  const std::vector<cv::Mat>  &chamfer_map_;
  double model_pt_[3];
};

void optimizeChamferStack( cv::Mat_<double> &r_vec, cv::Mat_<double> &t_vec, 
                      cv_ext::CameraIntrinsicParameters &i_params,
                      const std::vector<cv::Point3f> &raster_pts,
                      const std::vector<cv::Mat> &dist_img )
{
  double transf[3] = { t_vec(0,0), t_vec(1,0), r_vec(2,0) };
  double const_transf[3] = { t_vec(2,0), r_vec(0,0), r_vec(1,0) };
  
  ceres::Problem problem;
  for (int i = 0; i < raster_pts.size(); ++i) 
  {
    // Each Residual block takes a point and a camera as input and outputs a 2
    // dimensional residual. Internally, the cost function stores the observed
    // image location and compares the reprojection against the observation.
    ceres::CostFunction* cost_function =
      ChamferResidual::Create( i_params, dist_img, raster_pts[i] );
      
    problem.AddResidualBlock(cost_function, NULL /* squared loss */, transf, const_transf );
  }
  
  problem.SetParameterBlockConstant(const_transf);
  
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  //options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.minimizer_progress_to_stdout = true;

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  std::cout << summary.FullReport() << "\n";
  
  r_vec(0,0) = const_transf[1];
  r_vec(1,0) = const_transf[2];
  r_vec(2,0) = transf[2];
  
  t_vec(0,0) = transf[0];
  t_vec(1,0) = transf[1];
  t_vec(2,0) = const_transf[0];
  
}

int main(int argc, char** argv)
{
  if( argc < 3 )
    fprintf(stderr,"Provide a DXF file and an input imag\n");
  
  cv::Mat_<double> r_vec = (cv::Mat_<double>(3,1) << 0,0,0),
                   t_vec = (cv::Mat_<double>(3,1) << 0,0,1.0);
          
  double fx = 3.7836102046931178e+003, fy = 3.7897374966115935e+003, 
        cx = 1.3511979719904882e+003, cy = 1.0490633089191706e+003;
        
  cv::Mat camera_matrix = (cv::Mat_<double>(3,3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
  cv::Mat dist_coeff = (cv::Mat_<double>(5,1) << -1.2443582147768216e-001, 
                                                  3.2200918758435065e-001,
                                                 -1.3077331614450378e-003, 
                                                  2.3675378418680513e-003,
                                                 -3.8484928781012356e-001);
  
  std::string dxf_file(argv[1]);
  RasterObjectModel obj_model;

  obj_model.setStepMeters(0.001);
  if(!obj_model.setDxfFile(dxf_file))
    return -1;

  cv_ext::CameraIntrinsicParameters i_params( camera_matrix, 2592,1944, 4.0, dist_coeff );
  RasterObjectModel::ModelProjectorPtr model_proj_ptr( new RasterObjectModel::ModelProjector( i_params ));
  obj_model.setProjector( model_proj_ptr );
  
  const std::vector<cv::Point3f> &raster_pts = obj_model.getPoints();
  std::vector<cv::Point2f> proj_pts;
  
  cv::Mat src_img = imread(argv[2], cv::IMREAD_GRAYSCALE), tmp_img, scaled_img;
  
  // Scale image (4.0)
  cv::pyrDown(src_img, tmp_img);
  cv::pyrDown(tmp_img,scaled_img);

  double *dbl_img = new double[scaled_img.cols*scaled_img.rows];

  for(int y = 0; y < scaled_img.rows; y++)
    for(int x=0; x < scaled_img.cols; x++)
      dbl_img[ x + y * scaled_img.cols ] = (double)scaled_img.at<uchar>(y,x);

  int n_segments;
  
  // double *dbl_segments = lsd(&n_segments, dbl_img, scaled_img.cols, scaled_img.rows);
  
  double *dbl_segments = LineSegmentDetection( &n_segments, dbl_img, scaled_img.cols, scaled_img.rows,
                                                1.0 /*scale*/, 
                                                1.0 /*sigma_scale*/, 
                                                0.8 /* quant*/,
                                                22.5 /* ang_th */, 
                                                0.0 /* log_eps */, 
                                                0.5 /* density_th */,
                                                1024 /* n_bins */,
                                                NULL, NULL, NULL );

  delete [] dbl_img;  
  std::vector<cv::Mat> dist_img;
  dist_img.resize(n_segments);
 
  cv_ext::SimpleTimer timer;
  timer.reset();
  
  cv::Mat global_seg_img = cv::Mat(scaled_img.size(), cv::DataType<uchar>::type, cv::Scalar(255));
  std::cout<<"n_segments : "<<n_segments<<std::endl;
  
  int tmp_n_segments = 0;
  for(int i = 0; i < n_segments; i++)
  {
    std::cout<<i<<std::endl;
    cv::Mat seg_img = cv::Mat(scaled_img.size(), cv::DataType<uchar>::type, cv::Scalar(255));
    dist_img[i] = cv::Mat(scaled_img.size(), cv::DataType<float>::type);
	
    cv::Vec4d s;
    s[0] = dbl_segments[7*i];
    s[1] = dbl_segments[7*i + 1];
    s[2] = dbl_segments[7*i + 2];
    s[3] = dbl_segments[7*i + 3];
  
    cv::Point2i pt1 = cv::Point2i(round(s[0]),round(s[1])),
		pt2 = cv::Point2i(round(s[2]),round(s[3]));

    if(pt1.x < 300 && pt1.y < 300 && pt2.x < 300 && pt2.y < 300 )
    {
      cv::line(seg_img, pt1, pt2, cv::Scalar(0), 1);
      cv::line(global_seg_img, pt1, pt2, cv::Scalar(0), 1);
      cv::distanceTransform(seg_img, dist_img[tmp_n_segments], cv::DIST_L2, cv::DIST_MASK_PRECISE );
      //cv_ext::showDebugImage(dist_img[i], "Dist");
      tmp_n_segments++;
    }
  }
  n_segments = tmp_n_segments;
  cv_ext::showDebugImage(global_seg_img, "Segments");
  
  std::cout<<"ChamferStack "<<timer.elapsedTimeMs()<<std::endl;
	
  delete dbl_segments;

  
  std::cout<<"Move with arrow and page up/down keys, rotate with a, s, w, z, q, e keys"<<std::endl;
  bool exit_now = false, optimize = false;
  while( !exit_now )
  {
    if( optimize )
    {
      timer.reset();
      optimizeChamferStack(r_vec, t_vec, i_params, raster_pts, dist_img );
      std::cout<<"optimizeChamferStack "<<timer.elapsedTimeMs()<<std::endl;
      optimize = false;
    }
    cv::Mat dbg_img = cv::Mat(cv::Size(scaled_img.rows,scaled_img.cols), 
                              cv::DataType<cv::Vec3b>::type);
    cv::cvtColor(scaled_img, dbg_img, cv::COLOR_GRAY2BGR);
    obj_model.projectRaster(r_vec, t_vec, proj_pts );
    drawPoints< cv::Point2f >(dbg_img, proj_pts );
    cv::imshow("test_dxf", dbg_img);
    

    int key = cv::waitKey();
    switch(key)
    {
      case 65362:
      case 1113938:
        t_vec.at<double>(1,0) -= 0.01;
        break;
      case 65364:
      case 1113940:
        t_vec.at<double>(1,0) += 0.01;
        break;
      case 65361:
      case 1113937:
        t_vec.at<double>(0,0) -= 0.01;
        break;
      case 65363:
      case 1113939:
        t_vec.at<double>(0,0) += 0.01;
        break;
      case 65365:
      case 1114027:
        t_vec.at<double>(2,0) -= 0.01;
        break;
      case 65366:
      case 1114029:
        t_vec.at<double>(2,0) += 0.01;
        break;
      case 'a':
      case 'A':
      case 1048673 :
        r_vec.at<double>(1,0) += 0.01;
        break;  
      case 's':
      case 'S':
      case 1048691 :
        r_vec.at<double>(1,0) -= 0.01;
        break;  
      case 'w':
      case 'W':
      case 1048695 :
        r_vec.at<double>(0,0) += 0.01;
        break;  
      case 'z':
      case 'Z':
      case 1048698 :
        r_vec.at<double>(0,0) -= 0.01;
        break;  
      case 'q':
      case 'Q':
      case 1048689 :
        r_vec.at<double>(2,0) += 0.01;
        break;  
      case 'e':
      case 'E':
      case 1048677 :
        r_vec.at<double>(2,0) -= 0.01;
        break;  
      case '\n':
        std::cout<<"Optimize\n";
        optimize = true;     
        break;
      case 27:
      case 1048603:
        exit_now = true;
        break;
    }
  }
  
  return 0;
}