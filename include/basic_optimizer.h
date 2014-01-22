#ifndef BASIC_OPTIMIZER_H
#define BASIC_OPTIMIZER_H

class BasicOptimizer
{

public:
  BasicOptimizer();
  virtual ~BasicOptimizer();
  
  void setMaxIterations( unsigned int n_iter ){ num_iterations_ = n_iter; }
  void optimize();
  
protected:
  
  virtual int getNumParams() const = 0;
  virtual int getDataSize() const = 0;
  virtual void paramsFromArray( const double *input_params ) = 0;
  virtual void paramsToArray( double *output_params ) const = 0;
  virtual void computeResidualas( double *errors ) = 0;

  friend void evaluateCallback ( const double *params, int m_dat, const void *data,
                                        double *f_vec, int *userbreak);
  
private:
  unsigned int num_iterations_;
  
};

#endif // BASIC_OPTIMIZER_H
