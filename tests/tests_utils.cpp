#include "tests_utils.h"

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