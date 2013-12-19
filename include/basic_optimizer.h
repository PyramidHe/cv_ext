#ifndef BASIC_OPTIMIZER_H
#define BASIC_OPTIMIZER_H

class BasicOptimizer
{

public:
  BasicOptimizer();
  virtual ~BasicOptimizer();
  
  void optimize();
  
protected:
  
  virtual int getNumParams() = 0;
  virtual int getDataSize() = 0;
  virtual void paramsFromArray( const double *input_params ) = 0;
  virtual void paramsToArray( double *output_params ) = 0;
  virtual void computeResidualas( double *errors ) = 0;

  friend void evaluateCallback ( const double *params, int m_dat, const void *data,
                                        double *f_vec, int *userbreak);
};

#endif // BASIC_OPTIMIZER_H
