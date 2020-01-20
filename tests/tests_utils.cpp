#include "tests_utils.h"

bool identicalMats( const cv::Mat &m1, const cv::Mat &m2 )
{
  cv::Mat cmp_m;
  cv::compare(m1,m2,cmp_m, cv::CMP_NE);
  return cv::countNonZero(cmp_m) == 0;
}