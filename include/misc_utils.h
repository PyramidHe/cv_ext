#ifndef CV_EXT_MISC_UTILS_H
#define CV_EXT_MISC_UTILS_H

#include <opencv2/opencv.hpp>

namespace cv_ext
{
  /**
   * @brief Normalize a general input angle between -M_PI and M_PI
   * 
   * @param ang The input angle
   * @return The normalized angle, [ -M_PI, M_PI )
   */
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
}
#endif // CV_EXT_MISC_UTILS_H
