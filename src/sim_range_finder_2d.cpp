#include <stdexcept>
#include <limits>
#include <cmath>
#include <omp.h>

#include "sim_range_finder_2d.h"
#include "cv_img_inspection_primitives.h"
#include "quadratic_fitting.h"

/** TODO
 *
 * - Check here this interpolation (used to for maps with anti-aliasing)
 */


SimRangeFinder2D::SimRangeFinder2D() :
  min_ang_ ( -M_PI ), max_ang_ ( M_PI ), ang_res_ ( M_PI/180 ),
  min_depth_ ( 0.0 ), max_depth_ ( DBL_MAX ),
  free_space_ ( 255 ), occupied_space_ ( 0 )
{}

SimRangeFinder2D::~SimRangeFinder2D() {}

void SimRangeFinder2D::setAngleRanges ( double min_ang, double max_ang )
{
  if ( min_ang >= max_ang )
    throw std::invalid_argument ( "Invalid range" );

  min_ang_ = min_ang;
  max_ang_ = max_ang;
  update();
}

void SimRangeFinder2D::setAngleResolution ( double ang_res )
{
  if ( ang_res <= 0 )
    throw std::invalid_argument ( "Invalid resolution" );

  ang_res_ = ang_res;
  update();
}

void SimRangeFinder2D::setDepthRanges ( double min_depth, double max_depth )
{
  if ( min_depth >= max_depth )
    throw std::invalid_argument ( "Invalid range" );

  min_depth_ = min_depth;
  max_depth_ = max_depth;
  update();
}

void SimRangeFinder2D::setMapValues ( uchar free_space, uchar occupied_space )
{
  if ( free_space == occupied_space )
    throw std::invalid_argument ( "Invalid values" );

  free_space_ = free_space;
  occupied_space_ = occupied_space;
}
void SimRangeFinder2D::setMap ( cv::Mat &map )
{
  if ( map.depth() != cv::DataType<uchar>::type || map.channels() != 1 ||
       !map.rows || !map.cols )
    throw std::invalid_argument ( "Unsopported map" );

  map_ = map.clone();
  update();
}

void SimRangeFinder2D::update()
{
  int n_beams = ( int ) floor ( ( max_ang_ - min_ang_ ) /ang_res_ );
  max_r_ = sqrt ( map_.cols*map_.cols + map_.rows*map_.rows );

  if ( max_r_ > max_depth_ )
    max_r_ = max_depth_;

  angles_.clear();
  angles_.resize ( n_beams );

  double ang = min_ang_;
  int i = 0;
  for ( ; i < n_beams; i++, ang += ang_res_ )
    angles_[i] = ang;
}

double normalizeAngle ( double ang )
{
  if ( ang >= -M_PI && ang < M_PI )
    return ang;

  double multiplier = floor ( ang / ( 2*M_PI ) );
  ang = ang - 2*M_PI*multiplier;
  if ( ang >= M_PI )
    ang = ang - 2*M_PI;

  if ( ang < -M_PI )
    ang = ang + 2*M_PI;

  return ang;
}

boost::shared_ptr< std::vector<double> >  SimRangeFinder2D::getScanAngles()
{
  boost::shared_ptr< std::vector<double> > angles_ptr ( new std::vector<double> ( angles_ ) );
  return angles_ptr;
}

// boost::shared_ptr< std::vector<double> >  SimRangeFinder2D::
//   getScan( cv::Point position, double orientation )
// {
//   boost::shared_ptr< std::vector<double> > scan_ptr( new std::vector<double>() );
//
//   if( map_.empty() )
//     return scan_ptr;
//
//   const int n_beams = angles_.size();
//   const int map_width = map_.cols, map_height = map_.rows;
//
//   std::vector<double> &scan = *scan_ptr;
//   scan.resize(n_beams,DBL_MAX);
//
//   #pragma omp parallel for
//   for(int i = 0; i < n_beams; i++)
//   {
//     // WARNING Check here
//     double ang = normalizeAngle(angles_[i] - orientation );
//     cv::Point end_p;
//     end_p.x = position.x + cvRound( max_r_*cos(ang) );
//     end_p.y = position.y - cvRound( max_r_*sin(ang) );
//     std::vector<cv::Point> beam_pts;
//     cv_ext::getLinePoints(position, end_p, beam_pts);
//     int line_size = beam_pts.size();
//     for(int r = 1; r < line_size; r++)
//     {
//       int x = beam_pts[r].x, y = beam_pts[r].y;
//       if (x < 1 || y < 1 || x > map_width - 2 || y > map_height - 2)
//           break;
//
//       uchar map_val = map_.at<uchar>(y, x);
//       if( map_val != free_space_ )
//       {
//         double depth = sqrt((position.x - beam_pts[r-1].x)*(position.x - beam_pts[r-1].x) +
//                             (position.y - beam_pts[r-1].y)*(position.y - beam_pts[r-1].y));
//         // WARNING Check here this interpolation (used to for maps with anti-aliasing)
//         if( free_space_ > occupied_space_ )
//           depth += (map_val - occupied_space_)/(free_space_ - occupied_space_);
//         else
//           depth += (occupied_space_ - map_val)/(occupied_space_ - free_space_);
//         scan[i] = depth;
//         break;
//       }
//     }
//   }
//
//   return scan_ptr;
// }

boost::shared_ptr< std::vector<double> >  SimRangeFinder2D::
getScan ( cv::Point position, double orientation )
{
  boost::shared_ptr< std::vector<double> > scan_ptr ( new std::vector<double>() );

  if ( map_.empty() )
    return scan_ptr;

  const int n_beams = angles_.size();
  const int map_width = map_.cols, map_height = map_.rows;

  std::vector<double> &scan = *scan_ptr;
  scan.resize ( n_beams,DBL_MAX );

  cv::Point2d init_p = cv::Point2d ( position.x + 0.5, position.y + 0.5 );
#pragma omp parallel for
  for ( int i = 0; i < n_beams; i++ )
  {
    double ang = normalizeAngle ( angles_[i] - orientation );
    double cos_ang = cos ( ang ), sin_ang = sin ( ang );

    cv::Point2d cur_p;
    uchar prev_val = free_space_;

    std::vector<double> val;
    for ( double r = 1.0; r < max_r_; r++ )
    {
      cur_p = cv::Point2d ( init_p.x + r*cos_ang, init_p.y + r*sin_ang );

      int i_x = int ( cur_p.x ), i_y = int ( cur_p.y );
      
      if ( i_x < 1 || i_y < 1 || i_x > map_width - 2 || i_y > map_height - 2 )
        break;

      uchar map_val = map_.at<uchar> ( i_y, i_x );
      
      if ( map_val == occupied_space_ )
      {
        double inc = 0.5;
        double actual_r = r - inc;

        for( int level = 0; level < 10; level++)
        {
          cur_p = cv::Point2d(init_p.x + actual_r*cos_ang, init_p.y + actual_r*sin_ang);

          i_x = int(cur_p.x); i_y = int(cur_p.y);

          map_val = map_.at<uchar>(i_y, i_x);
          if( map_val == occupied_space_ )
            actual_r -= inc;
          else
            actual_r += inc;

          inc /= 2;
        }

        // WARNING Check here this interpolation (used to for maps with anti-aliasing)

        if( free_space_ > occupied_space_ )
          actual_r -= (1.0 - (prev_val - occupied_space_)/(free_space_ - occupied_space_));
        else
          actual_r -= (1.0 - (occupied_space_ - prev_val)/(occupied_space_ - free_space_));

        scan[i] = actual_r;
        break;
        
      }
      prev_val = map_val;
    }
  }

  return scan_ptr;
}
// kate: indent-mode cstyle; indent-width 2; replace-tabs on; 
