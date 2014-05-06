#include <cstdio>
#include <string>

#include "debug_tools.h"
#include "raster_object_model.h"

void drawPointsWithNormals(cv::Mat &img, std::vector< cv::Point2f > &pts, 
                           std::vector< float > &normals, int length=10 )
{
  float m, dx,dy;
  cv::Point p1, p2;
  int pts_size = pts.size(), width = img.cols, height = img.rows;  
  for(int i = 0; i< pts_size; i++)
  {
    float &xc = pts[i].x, &yc = pts[i].y;
    
    dx = length*cos(normals[i]);
    dy = length*sin(normals[i]);
    
    p1.x = round(xc-dx/2);
    p1.y = round(yc-dy/2);
    p2.x = round(xc+dx/2);
    p2.y = round(yc+dy/2);

    if( p1.x >= 0 && p1.y >= 0 && p2.x >= 0 && p2.y >= 0 &&
        p1.x < width && p1.y < height && p2.x < width && p2.y < height )
    {
  
      cv::line(img, p1, p2, cv::Scalar(0,255,0), 1, 8, 0);
      img.at<cv::Vec3b>(round(yc),round(xc)) = cv::Vec3b(255,255,255);
    }
  }
}

int main(int argc, char **argv)
{
  if( argc < 2 )
    fprintf(stderr,"Provide a DXF input file\n");

  cv::Mat r_vec = (cv::Mat_<double>(3,1) << 0,0,0),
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

  obj_model.setStepMeters(0.003);
  if(!obj_model.setDxfFile(dxf_file))
    return -1;
  
  RasterObjectModel::ModelProjectorPtr model_proj_ptr( new RasterObjectModel::ModelProjector( 
    camera_matrix, 2592,1944, dist_coeff ));
  obj_model.setProjector( model_proj_ptr );
  
  std::vector<cv::Point2f> raster_pts;
  std::vector<float> raster_normals;
  
  
 
  
//   for(int i = 0; i < raster_pts.size(); i++)
//   {
//     cv::Point2f p(round(raster_pts[i].x), round(raster_pts[i].y));
//     dbg_img.at<cv::Vec3b>(p.y, p.x) = cv::Vec3b( 255,255,255);
//   }
  
  std::cout<<"Move with arrow and page up/down keys, rotate with a, s, w, z, q, e keys"<<std::endl;
  bool exit_now = false;
  while( !exit_now )
  {
    cv::Mat dbg_img = cv::Mat(cv::Size(2592,1944), cv::DataType<cv::Vec3b>::type, CV_RGB( 0,0,0));
    obj_model.projectRasterWithNormals(r_vec, t_vec, raster_pts, raster_normals);
    drawPointsWithNormals(dbg_img, raster_pts, raster_normals);
    cv::imshow("test_dxf", dbg_img);
    
    int key = cv::waitKey();
    switch(key)
    {
      case 65362:
        t_vec.at<double>(1,0) -= 0.01;
        break;
      case 65364:
        t_vec.at<double>(1,0) += 0.01;
        break;
      case 65361:
        t_vec.at<double>(0,0) -= 0.01;
        break;
      case 65363:
        t_vec.at<double>(0,0) += 0.01;
        break;
      case 65365:
        t_vec.at<double>(2,0) -= 0.01;
        break;
      case 65366:
        t_vec.at<double>(2,0) += 0.01;
        break;
      case 'a':
      case 'A':
        r_vec.at<double>(1,0) += 0.01;
        break;  
      case 's':
      case 'S':
        r_vec.at<double>(1,0) -= 0.01;
        break;  
      case 'w':
      case 'W':
        r_vec.at<double>(0,0) += 0.01;
        break;  
      case 'z':
      case 'Z':
        r_vec.at<double>(0,0) -= 0.01;
        break;  
      case 'q':
      case 'Q':
        r_vec.at<double>(2,0) += 0.01;
        break;  
      case 'e':
      case 'E':
        r_vec.at<double>(2,0) -= 0.01;
        break;  
      case 27:
        exit_now = true;
        break;
    }
  }
  
  return 0;
}

