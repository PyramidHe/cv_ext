#include "quadratic_fitting.h"

QuadraticFitting::QuadraticFitting( double a,  double b,  double c ) : 
  BasicOptimizer(), a_(a), b_(b), c_(c)
{

}

QuadraticFitting::~QuadraticFitting()
{

}

void QuadraticFitting::paramsFromArray( const double *input_params )
{
  a_ = input_params[0];
  b_ = input_params[1];
  c_ = input_params[2];  
}

void QuadraticFitting::paramsToArray( double *output_params ) const
{
  output_params[0] = a_;
  output_params[1] = b_;
  output_params[2] = c_;
}

void QuadraticFitting::computeResidualas( double *errors )
{
  int err_size = points_ptr_->size();
  
  std::vector<cv::Point2d> &points = *points_ptr_;
  for( int i = 0; i < err_size; i++)
  {
    double x = points[i].x;
    errors[i] = points[i].y - (a_ + b_*x + c_*x*x);
  }
  
// #define ERR_TRESH 0.2
// #define OUT_RATIO 1.0
// 
//   int n_oulier = 0;
//   for( int i = 0; i < err_size; i++)
//   {
//     if( fabs(errors[i]) > ERR_TRESH ) n_oulier++;
//   }
//   
//   if( n_oulier < OUT_RATIO*err_size)
//   {
//     for( int i = 0; i < err_size; i++)
//     {
//       if( fabs(errors[i]) > ERR_TRESH ) errors[i] = errors[i]>0?ERR_TRESH:-ERR_TRESH;
//     } 
//   }
//   
//   std::cout<<"n_oulier : "<<n_oulier<<" on "<<err_size<<" samples"<<std::endl;
}