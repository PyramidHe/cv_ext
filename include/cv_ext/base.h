#pragma once

#include <opencv2/opencv.hpp>

namespace cv_ext
{
/**
 * @brief Normalize a general input angle between -M_PI and M_PI
 *
 * @param ang The input angle
 * @return The normalized angle, [ -M_PI, M_PI )
 */
template < typename _T > inline _T normalizeAngle ( _T ang )
{
  if ( ang >= _T ( -M_PI ) && ang < _T ( M_PI ) )
    return ang;

  _T multiplier = floor ( ang / ( _T ( 2.0*M_PI ) ) );
  ang = ang - _T ( 2*M_PI ) *multiplier;
  if ( ang >= _T ( M_PI ) )
    ang = ang - _T ( 2.0*M_PI );

  if ( ang < _T ( -M_PI ) )
    ang = ang + _T ( 2.0*M_PI );

  return ang;
}

/**
 * @brief Provide the L2-norm of a 2D point
 *
 * @param pt The input point
 * @return The L2-norm
 * 
 * The template type _TPoint2D represents a 2D point (e.g., cv::Point2d ). 
 * It should have x and y fields, and basic constructors like 
 * _TPoint2D(T _x, T _y) where Typename _T represents the 
 * depth type (e.g., float, double, ...)
 */
template<typename _TPoint2D> static inline
double norm2(const _TPoint2D& pt)
{
  return std::sqrt( double(pt.x)*pt.x + double(pt.y)*pt.y );
}

/**
 * @brief Provide the L2-norm of a 3D point
 *
 * @param pt The input point
 * @return The L2-norm
 * 
 * The template type _TPoint3D represents a 3D point (e.g., cv::Point3d ). 
 * It should have x, y and z fields, and basic constructors like 
 * _TPoint3D(T _x, T _y, T _z) where Typename _T represents the 
 * depth type (e.g., float, double, ...)
 */
template<typename _TPoint3D> static inline
double norm3(const _TPoint3D& pt)
{
  return std::sqrt( double(pt.x)*pt.x + double(pt.y)*pt.y + double(pt.z)*pt.z );
}

}
