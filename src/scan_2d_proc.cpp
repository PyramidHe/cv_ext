#include "scan_2d_proc.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>

#include "quadratic_fitting.h"

/* TODO 
 * 
 * Autocomputation of the filt_size size in smoothScan
 */

void scan2d_proc::smoothScan( std::vector<double> &src_scan, 
                              std::vector<double> &dst_scan, 
                              int filt_size, double std_dev )
{
  if(filt_size < 3)
  {
    std::cout<<"Warning: wrong filter size: "<<filt_size<<". Using default filter size 5\n";
    filt_size = 3;
  }

  int scan_size = src_scan.size();
    
  if( filt_size >= scan_size/2)
  {
    std::cout<<"Warning: filter size is too large: "<<filt_size<<". Using a smaller filter size\n";
    filt_size = scan_size/2 - 2;
  }    
  
  if(!filt_size%2)
    filt_size++;
  

  dst_scan.clear();
  dst_scan.resize(scan_size);
  
  std::vector<double> tmp_scan, kernel;

  tmp_scan.resize(scan_size + filt_size - 1);
  
  // Wrap borders and save expanded scan in tmp_scan
  for(int i = 0, j = scan_size - filt_size/ 2; i < scan_size + filt_size - 1; i++, j++)
    tmp_scan[i] = src_scan[j%scan_size];
  
  if( std_dev <= 0 )
  {
    // If std_dev <= 0, use a simple box filter
    double filt_val = 1.0/filt_size;
    kernel.assign(filt_size, filt_val);
  }
  else
  {
    // Otherwise use a gaussian filter
    kernel.resize(filt_size);
    for( int diff = 0; diff <= filt_size/2; diff++)
    {
      double pdf_gaussian = ( 1.0 / ( std_dev * sqrt(2*M_PI) ) ) * 
                              exp( -0.5 * pow( double(diff)/std_dev, 2.0 ) );
      kernel[filt_size/2 - diff] = kernel[filt_size/2 + diff] = pdf_gaussian;
    }
    
    // Normalize the kernel
    double k_sum = 0.0;
    for(int i = 0; i < filt_size; i++ )
      k_sum += kernel[i];
    
    for(int i = 0; i < filt_size; i++ )
      kernel[i] /= k_sum;
  }
  
  // Filter the scan
  for(int i = filt_size/2; i < scan_size + filt_size/2; i++)
  {
    double dst_val = 0.0;
    for(int i_filter = 0, j = i - filt_size/2; i_filter < filt_size; i_filter++, j++)
      dst_val += kernel[i_filter]*tmp_scan[j];
    dst_scan[i - filt_size/2] = dst_val;
  }
}

int scan2d_proc::findMinBeam( std::vector<double> &scan, double dist_tresh, bool fit_quadratic )
{
  double min_depth = std::numeric_limits<double>::max();
  int i, idx_min, i_l, i_h, 
      n_sup = 0, scan_size = scan.size();
      
  for(i = 0; i < scan_size; i++ )
  {
    if( scan[i] < min_depth )
    {
      min_depth = scan[i];
      idx_min = i;
    }
  }
  
  i_l = idx_min;
  while(scan[i_l] <= min_depth + dist_tresh && n_sup < scan_size)
  {
    i_l--;
    if(i_l<0) i_l = scan_size - 1;
    n_sup++;
  }
  std::cout<<"n_sup before"<<n_sup<<" ";

  // Circle case
  if(n_sup == scan_size)
    return 0;
  
  i_h = idx_min;
  while(scan[i_h] <= min_depth + dist_tresh)
  {
    i_h++;
    if(i_h >= scan_size) i_h = 0;
    n_sup++;
  }
  
  
  std::cout<<"n_sup "<<n_sup<<" min_depth "<<min_depth<<std::endl;
  //idx_min = (std::min(i_h, i_l) + n_sup/2)%scan_size ;
  
//   if( i_l < i_h )
//     idx_min = (i_l + std::abs(i_l - i_h))%scan_size;
//   else
//     idx_min = (i_h + std::abs(i_l - i_h))%scan_size;
//   std::cout<<n_sup<<" "<<std::abs(i_h-i_l)<<std::endl;
  
  if( fit_quadratic && n_sup > 10 )
  {
    boost::shared_ptr< std::vector< cv::Point2d > > points_ptr( new std::vector< cv::Point2d >() );
    std::vector<cv::Point2d> &points = *points_ptr;
    points.resize(n_sup);
    int i_scan = i_l;
    std::cout<<std::endl;
    for(int i = 0; i < n_sup; i++ )
    {
      points[i].x = i;
      points[i].y = scan[i_scan];
      i_scan = (i_scan+1)%scan_size;
      std::cout<<points[i].y<<" ";
    }
    std::cout<<std::endl;

    double a, b, c;
    
    QuadraticFitting quad_fit;
    quad_fit.setPoints(points_ptr);
    quad_fit.optimize();
    quad_fit.getParams(a,b,c);
    std::cout<<a<<" "<<b<<" "<<c<<std::endl;

    idx_min = i_l + round(-b/(2*c));
  }
  else
    idx_min = (i_l + n_sup/2)%scan_size;
  
  //return (idx_min2 + scan_size/2)%scan_size;
  return idx_min%scan_size;
}