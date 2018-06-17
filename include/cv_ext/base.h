#pragma once

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

namespace cv_ext
{

/**
 * @brief Simple but efficient function to round a positive real value to nearest integer value
 *
 * @tparam _T Data type (e.g., float, double, ...)
 * 
 * @param[in] val The value to be rounded, it should be >= 0
 * @return The rounded value
 *
 * \note For negative input values, the returned results will be wrong
 */
template < typename _T > inline int roundPositive ( _T val )
{
  return ((int)(val + 0.5f));
}

/**
 * @brief Simple but efficient function to round a negative real value to nearest integer value
 *
 * @tparam _T Data type (e.g., float, double, ...)
 * 
 * @param[in] val The value to be rounded, it should be <= 0
 * @return The rounded value
 *
 * \note For positive input values, the returned results will be wrong
 */
template < typename _T > inline int roundNegative ( _T val )
{
  return ((int)(val - 0.5f));
}

/**
 * @brief BUG Returns an approximation ot the arc tangent of x
 *
 * @param[in] x Value whose arc tangent is computed.
 * @return Principal arc tangent of x (approximatred)
 *
 * This is a fast arctan approximation taken from the paper:
 *
 * Rajan, S. Sichun Wang Inkol, R. Joyal, A., "Efficient approximations for the arctangent function", May 2006
 *
 * The code comes from the webpage: http://nghiaho.com/?p=997
 */
// inline double fastAtan( double x )
// {
//   // 0.78539816339744830962 =~ M_PI/4
//   return 0.7853 * x - x * ( fabs(x) - 1) * (0.2447 + 0.0663*fabs(x) );
// }


/**
 * @brief Normalize a general input angle between -M_PI and M_PI
 *
 * @tparam _T Data type (e.g., float, double, ...)
 * 
 * @param[in] ang The input angle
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
 * @tparam _TPoint2D The 2D point type (e.g., cv::Point2d ).  It should have x and y fields, 
 *                   and basic constructors like _TPoint2D(_T x, _T y) where _T represents the 
 *                   data type (e.g., float, double, ...)
 * 
 * @param[in] pt The input point
 * @return The L2-norm
 */
template<typename _TPoint2D> static inline
double norm2D(const _TPoint2D& pt)
{
  return std::sqrt( double(pt.x)*pt.x + double(pt.y)*pt.y );
}

/**
 * @brief Provide the L2-norm of a 3D point
 *
 * @tparam _TPoint3D The 3D point type (e.g., cv::Point3d ).  It should have x, y and z fields, 
 *                   and basic constructors like _TPoint2D(_T x, _T y, _T z) where _T represents the 
 *                   data type (e.g., float, double, ...)
 * 
 * @param[in] pt The input point
 * @return The L2-norm
 */
template<typename _TPoint3D> static inline
double norm3D(const _TPoint3D& pt)
{
  return std::sqrt( double(pt.x)*pt.x + double(pt.y)*pt.y + double(pt.z)*pt.z );
}

/**
 * @brief Normalize a input 2D point to be in the unit sphere
 *
 * @tparam _TPoint2D The 2D point type (e.g., cv::Point2d ).  It should have x and y fields, 
 *                   and basic constructors like _TPoint2D(_T x, _T y) where _T represents the 
 *                   data type (e.g., float, double, ...)
 * 
 * @param[in] src_pt The input point
 * 
 * @return The normalized point
 */
template<typename _TPoint2D> static inline
  _TPoint2D normalize2DPoint(const _TPoint2D& src_pt )
{
  _TPoint2D dst_pt;
  double eta = 1.0/cv_ext::norm2D(src_pt);
  dst_pt.x = eta*src_pt.x;
  dst_pt.y = eta*src_pt.y;
  return dst_pt;
}

/**
 * @brief Normalize a input 3D point to be in the unit sphere
 *
 * @tparam _TPoint3D The 3D point type (e.g., cv::Point3d ).  It should have x, y and z fields, 
 *                   and basic constructors like _TPoint2D(_T x, _T y, _T z) where _T represents the 
 *                   data type (e.g., float, double, ...)
 * 
 * @param[in] src_pt The input point
 * 
 * @return The normalized point
 */
template<typename _TPoint3D> static inline
  _TPoint3D normalize3DPoint(const _TPoint3D& src_pt )
{
  _TPoint3D dst_pt;
  double eta = 1.0/cv_ext::norm3D(src_pt);
  dst_pt.x = eta*src_pt.x;
  dst_pt.y = eta*src_pt.y;
  dst_pt.z = eta*src_pt.z;
  return dst_pt;
}

/**
 * @brief This function computes the distance in radians between two rotations represented by 3x3 rotation matrices
 *
 * @tparam _T Data type (e.g., float, double, ...)
 * 
 * @param[in] r_mat0 Orthogonal 3x3 matrix representing the first rotation
 * @param[in] r_mat1 Orthogonal 3x3 matrix representing the second rotation
 * 
 * @return The computed distance
 */
template<typename _T>
  _T rotationDist( Eigen::Matrix<_T, 3, 3> r_mat0, Eigen::Matrix<_T, 3, 3> r_mat1 )
{
  return acos( 0.5*( (r_mat0*r_mat1.transpose()).trace() - 1.0) );
}

/** @brief Template class specifying an user defined i.

@tparam _T The domain (i.e., basics data type) where the interval is defined 
*/
template < typename _T > class Interval
{
public:
  
  Interval(){};
  Interval( _T start, _T end): start(start), end(end){};
  _T size() const { return end - start; };
  /** @brief This method returns true if the object defines an empty, zero size interval */
  inline bool empty() const { return start == end; };
  /** @brief This method returns true if the object defines an interval that includes the whole domain fo the type _T */
  inline bool full() const 
  { 
    return start == std::numeric_limits< _T >::lowest() && end == std::numeric_limits< _T >::max();
  };
  /** @brief This method sets an interval to define the whole domain fo type _T */
  inline void setFull()
  { 
    start = std::numeric_limits< _T >::lowest();
    end = std::numeric_limits< _T >::max();
  };
  
  inline bool within( _T val ){ return val >= start && val <= end; };
  
  _T start = _T(0), end = _T(0);
};


template < typename _T > inline bool operator == ( const Interval< _T >& i1, const Interval< _T >& i2 )
{
  return i1.start == i2.start && i1.end == i2.end;
}

template < typename _T > inline std::ostream& operator<<( std::ostream& os, const Interval< _T > in )  
{
  os <<"[ " << in.start << ", " << in.end << " ]";
  return os;  
}  

typedef Interval<int> IntervalI;
typedef Interval<float> IntervalF;
typedef Interval<double> IntervalD;

}
