#include "basic_optimizer.h"

#include <iostream>

extern "C" 
{
#include "lmmin.h"
}

void evaluateCallback ( const double *params, int m_dat, const void *data,
                               double *f_vec, int *userbreak)
{
  BasicOptimizer *optimizer = (BasicOptimizer *)data;
  optimizer->paramsFromArray( params );
  optimizer->computeResidualas(f_vec);
}


BasicOptimizer::BasicOptimizer() :
num_iterations_(100)
{

}

BasicOptimizer::~BasicOptimizer()
{

}

void BasicOptimizer::optimize()
{
  int n_params = getNumParams();
  double params[n_params];
  paramsToArray( params );
  int m_dat = getDataSize();
      
  lm_control_struct control = lm_control_double;
//   { 
//     1.e-7, /* Relative error desired in the sum of squares.
//               Termination occurs when both the actual and
//               predicted relative reductions in the sum of squares
//               are at most ftol. */      
//     
//     1.e-7, /* Relative error between last two approximations.
//               Termination occurs when the relative error between
//               two consecutive iterates is at most xtol. */
//     1.e-7, /* Orthogonality desired between fvec and its derivs.
//               Termination occurs when the cosine of the angle
//               between fvec and any column of the Jacobian is at
//               most gtol in absolute value. */
//     1.e-7, /* Step used to calculate the Jacobian, should be
//               slightly larger than the relative error in the
//               user-supplied functions. */
//     
//     100.0, /* Used in determining the initial step bound. This
//               bound is set to the product of stepbound and the
//               Euclidean norm of diag*x if nonzero, or else to
//               stepbound itself. In most cases stepbound should lie
//               in the interval (0.1,100.0). Generally, the value
//               100.0 is recommended. */
//     100,   /* Used to set the maximum number of function evaluations
//                  to patience*(number_of_parameters+1). */
//     
//     1,     /* If 1, the variables will be rescaled internally.
//               Recommended value is 1. */
// 
//     NULL,  0, -1, -1 };
    //lm_control_float;
  
  //control.epsilon = 1.e-10;
   lm_status_struct status;
//   control.patience = num_iterations_/n_params;
//   if( control.patience < 5) control.patience = 5;
  
//   control = {
//     1.e-8,      1.e-8,      1.e-8,      1.e-8,      100., 100, 1,
//     NULL, 0, -1, -1 };
    
  lmmin( n_params, params, m_dat, this, evaluateCallback, &control, &status );
  
//   std::cout<<"fnorm : "<<status.fnorm<<std::endl;
  if( status.outcome )
    std::cout<<"outcome : "<<lm_infmsg[status.outcome]<<std::endl;
  
  paramsFromArray( params );
}