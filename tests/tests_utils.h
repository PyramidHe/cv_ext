#pragma once

#include <cstdlib>
#include <ctime>
#include <opencv2/opencv.hpp>

#include <iostream>

#define GTEST_COUT   std::cout << "\033[0;32m" << "[          ] " << "\033[0;0m"

template <typename _T> void fillRandom( cv::Mat &m )
{
  srand(time(NULL));
  for( int r = 0; r < m.rows; r++ )
  {
    _T *r_ptr = m.ptr<_T>(r);
    for (int c = 0; c < m.cols * m.channels(); c++)
      *r_ptr++ = static_cast<_T>(rand());
  }
}

bool identicalMats(const cv::Mat &m1, const cv::Mat &m2 );
bool quasiIdenticalMats( const cv::Mat &m1, const cv::Mat &m2, double epsilon );