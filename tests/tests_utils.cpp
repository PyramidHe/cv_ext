#include "tests_utils.h"

#include "cv_ext/pinhole_scene_projector.h"
#include "cv_ext/drawing.h"
#include "cv_ext/image_inspection.h"

bool identicalMats( const cv::Mat &m1, const cv::Mat &m2 )
{
  if( m1.size() != m2.size() || m1.type() != m2.type() )
    return false;

  cv::Mat cmp_m;
  cv::compare(m1,m2,cmp_m, cv::CMP_NE);
  return cv::countNonZero(cmp_m) == 0;
}

bool quasiIdenticalMats( const cv::Mat &m1, const cv::Mat &m2, double epsilon )
{
  if( m1.size() != m2.size() || m1.type() != m2.type() || m1.channels() != 1 )
    return false;

  cv::Mat diff_m;
  cv::Mat d_m1, d_m2;
  m1.convertTo(d_m1, cv::DataType<double>::type);
  m2.convertTo(d_m2, cv::DataType<double>::type);
  cv::absdiff( d_m1,d_m2,diff_m );
  return cv::countNonZero( diff_m > epsilon ) == 0;
}

std::vector< cv::Point2f > generateCheckerboardImage( cv::Mat &cb_img, const cv_ext::PinholeCameraModel &cam_model,
                                                      const cv::Size &board_size, float square_len,
                                                      const cv::Mat_<double> &r_vec, const cv::Mat_<double> &t_vec,
                                                      bool has_white_circle )
{
  cv::Size actual_size = board_size;
  actual_size.width += 2;
  actual_size.height += 2;
  int num_corners = actual_size.width*actual_size.height;
  std::vector<cv::Point3f> corners(num_corners);
  float x, y = 0;
  for( int r = 0; r < actual_size.height; r++, y += square_len )
  {
    x = 0;
    for( int c = 0; c < actual_size.width; c++, x += square_len )
    {
      int idx = r*actual_size.width + c;
      corners[idx].x = x;
      corners[idx].y = y;
      corners[idx].z = 0;
    }
  }

  cb_img.create(cam_model.imgSize(), cv::DataType<uchar>::type);
  cb_img.setTo(cv::Scalar(128));

  std::vector<cv::Point2f> proj_corners;
  cv_ext::PinholeSceneProjector scene_proj( cam_model );
  scene_proj.setTransformation(r_vec, t_vec);
  scene_proj.projectPoints(corners, proj_corners);

  for( int r = 0; r < actual_size.height - 1; r++ )
  {
    for( int c = 0; c < actual_size.width  - 1; c++ )
    {
      cv::Scalar color = ((r+c)%2)?255:0;
      int idx[4] = { r*actual_size.width + c, r*actual_size.width + c+1,
                     (r+1)*actual_size.width + c+1, (r+1)*actual_size.width + c };
      for( int i = 0; i < 4; i++ )
        cv::line(cb_img, proj_corners[idx[i]], proj_corners[idx[(i+1)%4]], color );


      cv::Point center( (proj_corners[idx[0]].x + proj_corners[idx[2]].x)/2,
                        (proj_corners[idx[0]].y + proj_corners[idx[2]].y)/2 );
      if( center.x >= 0 && center.y >= 0 && center.x < cb_img.cols && center.y < cb_img.rows )
      {
        cv::floodFill(cb_img, center, color );
      }
      else
      {
        bool fill_square = false;
        cv::Point pt;
        for( int i = 0; i < 4; i++ )
        {
          pt = proj_corners[idx[i]];
          if( pt.x >= 1 && pt.y >= 1 && pt.x <  cb_img.cols -1 && pt.y < cb_img.rows - 1 )
          {
            fill_square = true;
            break;
          }
        }

        if( fill_square )
        {
          std::vector<cv::Point> line_pts;
          cv_ext::getLinePoints( center, pt, line_pts );
          for( int j = 1; j < static_cast<int>(line_pts.size()) - 1; j++ )
          {
            if( line_pts[j].x >= 0  && line_pts[j].y >= 0 &&
                line_pts[j].x < cb_img.cols && line_pts[j].y < cb_img.rows )
            {
              cv::floodFill(cb_img, line_pts[j], color );
              break;
            }
          }
        }
      }
    }
  }

  if( has_white_circle )
  {
    corners.resize(4);
    float orig = square_len + square_len/3;
    corners[0].x = orig; corners[0].y = orig;
    corners[1].x = orig + square_len/3; corners[1].y = orig;
    corners[2].x = orig + square_len/3; corners[2].y = orig + square_len/3;
    corners[3].x = orig; corners[3].y = orig + square_len/3;


    scene_proj.projectPoints(corners, proj_corners);

    cv::Scalar color(255);

    for( int i = 0; i < 4; i++ )
      cv::line(cb_img, proj_corners[i], proj_corners[(i+1)%4], color );

    cv::Point center( (proj_corners[0].x + proj_corners[2].x)/2,
                      (proj_corners[0].y + proj_corners[2].y)/2 );
    if( center.x >= 0 && center.y >= 0 && center.x < cb_img.cols && center.y < cb_img.rows )
    {
      cv::floodFill(cb_img, center, color );
    }
    else
    {
      bool fill_square = false;
      cv::Point pt;
      for( int i = 0; i < 4; i++ )
      {
        pt = proj_corners[i];
        if( pt.x >= 1 && pt.y >= 1 && pt.x <  cb_img.cols -1 && pt.y < cb_img.rows - 1 )
        {
          fill_square = true;
          break;
        }
      }

      if( fill_square )
      {
        std::vector<cv::Point> line_pts;
        cv_ext::getLinePoints( center, pt, line_pts );
        for( int j = 1; j < static_cast<int>(line_pts.size()) - 1; j++ )
        {
          if( line_pts[j].x >= 0  && line_pts[j].y >= 0 &&
              line_pts[j].x < cb_img.cols && line_pts[j].y < cb_img.rows )
          {
            cv::floodFill(cb_img, line_pts[j], color );
            break;
          }
        }
      }
    }
  }

  std::vector<cv::Point2f> proj_internal_corners;
  proj_internal_corners.reserve(board_size.width*board_size.height);
  for( int r = 1; r < actual_size.height - 1; r++ )
  {
    for (int c = 1; c < actual_size.width - 1; c++)
    {
      int idx = r * actual_size.width + c;
      proj_internal_corners.push_back(proj_corners[idx]);
    }
  }
  return proj_internal_corners;
}