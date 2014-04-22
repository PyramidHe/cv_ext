#ifndef QUADRATIC_FITTING_H
#define QUADRATIC_FITTING_H

#include <vector>
#include <boost/shared_ptr.hpp>
#include <opencv2/opencv.hpp>

#include "basic_optimizer.h"

/** TODO
 * 
 * Check if the points has been set
 */

class QuadraticFitting : public BasicOptimizer
 {
public:
  QuadraticFitting( double a = 0.0,  double b = 0.0,  double c = 0.0 );
  virtual ~QuadraticFitting();

  void setPoints( boost::shared_ptr< std::vector< cv::Point2d > > &points_ptr)
  { points_ptr_ = points_ptr; };
  
  void setParams( double a,  double b,  double c ) { a_ = a; b_ = b; c_ = c; };
  void getParams( double &a,  double &b,  double &c ) { a = a_; b = b_; c = c_; };
  
protected:
  
  virtual int getNumParams() const { return 3; };
  virtual int getDataSize() const { return points_ptr_->size(); };
  virtual void paramsFromArray( const double *input_params );
  virtual void paramsToArray( double *output_params ) const;
  virtual void computeResidualas( double *errors );

private:

 double a_, b_, c_;
 boost::shared_ptr< std::vector< cv::Point2d > > points_ptr_;
};

#endif // QUADRATIC_FITTING_H
