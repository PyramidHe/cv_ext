#pragma once

#include <vector>

namespace cv_ext
{

/**
  * @brief Construct a unit spherical point cloud with points regularly distributed in the 
  *        whole surface. The template type _TPoint3D represents a general 3D point
  *        (compliant types defined in CV_EXT_3D_POINT_TYPES, see cv_ext/types.h)
  * 
  * @param[out] points Output 3D cloud
  * @param[in] num_refinements Number of interations used for trangles splitting
  * 
  * The sphere ("icosphere") is constructed starting from a an icosahedron 
  * (i.e., a polyhedron with 20 triangular faces, 30 edges and 12 vertices, see:
  *  http://en.wikipedia.org/wiki/Icosahedron ) recursively splitting each triangle 
  * into 4 smaller triangles.
  */
template < typename _TPoint3D > 
  void createIcosphere( std::vector<_TPoint3D> &sphere_points, int num_refinements );
  
/**
  * @brief Construct the unit spherical polar caps point cloud with 
  *        points regularly distributed in the whole surface. 
  *        The template type _TPoint3D represents a general 3D point
  *        (compliant types defined in CV_EXT_3D_POINT_TYPES, see cv_ext/types.h)
  * 
  * @param[out] points Output 3D cloud
  * @param[in] num_refinements Number of interations used for trangles splitting
  * @param[in] latitude_angle Cutting absolute latitude angle, in radians.
  * @param[in] only_north_cap If true, create only the upper pole of the sphere
  * 
  * \note If latitude_angle is 0, createIcospherePolarCap() provide a complete icosphere. If 
  * latitude_angle is pi, createIcospherePolarCap() provide just two points in the polse (or only
  * one if only_north_cap is set to true)
  * 
  * See createIcosphere() for further details about the icosphere
  */
template < typename _TPoint3D > 
  void createIcospherePolarCap( std::vector<_TPoint3D> &cap_points, int num_refinements, 
                                double latitude_angle, bool only_north_cap = false );
}