#include "tests_utils.h"

bool identicalMats( const cv::Mat &m1, const cv::Mat &m2 )
{
  if( m1.size() != m2.size() || m1.type() != m2.type() )
    return false;

  cv::Mat cmp_m;
  cv::compare(m1,m2,cmp_m, cv::CMP_NE);
  return cv::countNonZero(cmp_m) == 0;
}