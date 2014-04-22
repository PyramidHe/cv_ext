#ifndef SCAN_2D_PROC_H
#define SCAN_2D_PROC_H

#include <vector>

namespace scan2d_proc
{
 void smoothScan( std::vector<double> &src_scan, std::vector<double> &dst_scan, 
                  int filt_size = 5, double std_dev = -1);
 int findMinBeam( std::vector<double> &scan, double dist_tresh = 3.0,
                  bool fit_quadratic = true );
};

#endif // SCAN_2D_PROC_H
