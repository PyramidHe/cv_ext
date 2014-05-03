#include "scene_projector.h"
#include "simple_timer.h"

int main(int argc, char** argv)
{
  typedef double point_type;
  const int num_samples = 1000;
  
  cv::Mat r_vec(cv::Mat_<double>(3,1, 0.0)),
          t_vec(cv::Mat_<double>(3,1, 0.0));
    
  double fx = 517.30, fy = 516.50, 
        cx = 318.60, cy = 255.30;
        
  cv::Mat camera_matrix = (cv::Mat_<double>(3,3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
  cv::Mat dist_coeff = (cv::Mat_<double>(8,1) <<   -4.18023e-1, 5.07152440636e-1, 9.7214487e-4, 2.44e-5, -5.7843597214487474e-1, 
                        -2e-5, 4e-6, 1e-7);
  
  //dist_coeff = cv::Mat::zeros(8,1,CV_64F);
  std::vector< cv::Point3_<point_type> > sample_pts;
  std::vector< cv::Point_<point_type> > proj_pts_sp, proj_pts_cv;
 
  sample_pts.reserve(num_samples);
  double r1 , r2 , r3;
  for(int i = 0; i < num_samples; i++)
  {
    r1 = -0.5 + static_cast <double> (rand()) / static_cast <double> (RAND_MAX);
    r2 = -0.5 + static_cast <double> (rand()) / static_cast <double> (RAND_MAX);
    r3 = -0.5 + static_cast <double> (rand()) / static_cast <double> (RAND_MAX);        
    sample_pts.push_back(cv::Point3_<point_type>(r1, r2, 1.0 + r3));
  }
  
  cv_ext::SimpleTimer timer;
  
  // SceneProjector
  cv_ext::SceneProjector<point_type> s_proj( camera_matrix, 640, 480,  dist_coeff );  
  timer.reset();
  s_proj.projectPoints( sample_pts, proj_pts_sp );
  std::cout<<"SceneProjector: elapsedTime :"<<timer.elapsedTimeUs()<<" usec\n";

  // Open cv
  timer.reset();
  cv::projectPoints(sample_pts, r_vec, t_vec, camera_matrix,  dist_coeff, proj_pts_cv );
  std::cout<<"OpenCV: elapsedTime :"<<timer.elapsedTimeUs()<<" usec\n";
  
  for(int i = 0; i < num_samples; i++)
  {
    cv::Point_<point_type> diff(proj_pts_sp[i] - proj_pts_cv[i]);
    double dist = sqrt(diff.ddot(diff));
    if( dist > 1e-7)
      std::cout<<"Warning!!! SceneProjector vs OpenCV projected points difference :"
               <<std::endl<<proj_pts_sp[i] - proj_pts_cv[i]<<std::endl;
  }
  
  return 0;
}