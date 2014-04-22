#include <opencv2/opencv.hpp>

#include <cv_img_inspection_primitives.h>
#include "sim_range_finder_2d.h"
#include "scan_2d_proc.h"

int main(int argc, char** argv)
{
  cv::Mat map_img = cv::imread(argv[1], CV_LOAD_IMAGE_GRAYSCALE);

  SimRangeFinder2D sim_rf;
  sim_rf.setAngleResolution( M_PI/180);
  sim_rf.setMap(map_img);
  
  boost::shared_ptr< std::vector<double> >  angles_ptr = sim_rf.getScanAngles();    
  std::vector<double> angles = *angles_ptr;
  
  cv::Point p, end_p;
  for( p.x = 1; p.x < map_img.cols - 1; p.x++ )
  {
    for( p.y = 1; p.y < map_img.rows - 1; p.y+=10 )
    {
      
      if( map_img.at<uchar>(p.y,p.x) &&
          ( !map_img.at<uchar>(p.y,p.x + 1) || !map_img.at<uchar>(p.y,p.x - 1) || 
            !map_img.at<uchar>(p.y + 1,p.x) || !map_img.at<uchar>(p.y - 1, p.x) || 
            !map_img.at<uchar>(p.y + 1,p.x + 1) || !map_img.at<uchar>(p.y - 1,p.x - 1) || 
            !map_img.at<uchar>(p.y + 1,p.x - 1) || !map_img.at<uchar>(p.y - 1,p.x + 1)))
      {
        cv::Point tmp_p = p;
        if(!map_img.at<uchar>(tmp_p.y,tmp_p.x + 1)) tmp_p.x-=2;
        if(!map_img.at<uchar>(tmp_p.y,tmp_p.x - 1)) tmp_p.x+=2;
        if(!map_img.at<uchar>(tmp_p.y + 1,tmp_p.x)) tmp_p.y-=2;
        if(!map_img.at<uchar>(tmp_p.y - 1, tmp_p.x)) tmp_p.y+=2;
        if(!map_img.at<uchar>(tmp_p.y + 1,tmp_p.x + 1)) {tmp_p.x-=2; tmp_p.y-=2;}
        if(!map_img.at<uchar>(tmp_p.y - 1,tmp_p.x - 1)) {tmp_p.x+=2; tmp_p.y+=2;}
        if(!map_img.at<uchar>(tmp_p.y + 1,tmp_p.x - 1)) {tmp_p.x+=2; tmp_p.y-=2;}
        if(!map_img.at<uchar>(tmp_p.y - 1,tmp_p.x + 1)) {tmp_p.x-=2; tmp_p.y+=2;}
            
        
        cv::Mat debug_img = cv::Mat(map_img.size(), cv::DataType<cv::Vec3b>::type);
        cv::cvtColor(map_img, debug_img, CV_GRAY2BGR);
        
        boost::shared_ptr< std::vector<double> >  scan_ptr = sim_rf.getScan(tmp_p,0);    
        std::vector<double> scan = *scan_ptr;
    
        for( int i = 0; i < scan.size(); i++)
        {
          end_p.x = tmp_p.x + cvRound(scan[i]*cos(angles[i]));
          end_p.y = tmp_p.y + cvRound(scan[i]*sin(angles[i]));
          
          cv::line(debug_img, tmp_p, end_p, cvScalar(255,0,0));
        }
        std::vector<double> smoothed_scan;
        scan2d_proc::smoothScan( scan, smoothed_scan, 30, 5 );
        
        int i_norm = scan2d_proc::findMinBeam( smoothed_scan, 5.0, false );
//         end_p.x = tmp_p.x + cvRound(scan[i_norm]*cos(angles[i_norm]));
//         end_p.y = tmp_p.y + cvRound(scan[i_norm]*sin(angles[i_norm]));
        end_p.x = tmp_p.x + cvRound(200*cos(angles[i_norm]));
        end_p.y = tmp_p.y + cvRound(200*sin(angles[i_norm]));
        
        cv::line(debug_img, tmp_p, end_p, cvScalar(0,0,255));
        cv::imshow("src",debug_img);
        while(cv::waitKey() != 27);
      }
    }
  }
  return 0;
}

// void cv_ext :: plotLine(cv::Mat &img, int x0, int y0, int x1, int y1)
// {
//    int dx =  abs(x1-x0), sx = x0<x1 ? 1 : -1;
//    int dy = -abs(y1-y0), sy = y0<y1 ? 1 : -1; 
//    int err = dx+dy, e2; /* error value e_xy */
//  
//    for(;;){  /* loop */
//       img.at<uchar>(y0, x0) = 255;
//       if (x0==x1 && y0==y1) break;
//       e2 = 2*err;
//       if (e2 >= dy) { err += dy; x0 += sx; } /* e_xy+e_x > 0 */
//       if (e2 <= dx) { err += dx; y0 += sy; } /* e_xy+e_y < 0 */
//    }
// }
// 
// int main(int argc, char** argv)
// {
//   cv::Mat img = cv::Mat::zeros(480,640, cv::DataType<uchar>::type);
//   cv::Point p1(24,37), p2(500, 316);
//   cv_ext::plotLine(img, p1.x, p1.y, p2.x, p2.y);
//   std::vector<cv::Point> line_pts;
//   
//   cv_ext::getLinePoints( p1, p2, line_pts );
//   for(int i = 0; i < line_pts.size(); i++)
//   {
//     if( img.at<uchar>(line_pts[i].y, line_pts[i].x) != 255 )
//       return -1;
//     img.at<uchar>(line_pts[i].y, line_pts[i].x) = 0;
//   }
//   
//   std::cout <<"white pix : "<<cv::countNonZero(img)<<std::endl;
//   
//   cv::imshow("src",img);
//   while(cv::waitKey() != 27);
//   
//   return 0;
//   
// }