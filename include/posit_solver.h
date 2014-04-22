#pragma once

#include "posit_solver_defs.h"

namespace DenseRGBDAligner {

  typedef Eigen::Matrix<float, 2, 6> Matrix2_6f;


  struct PositSolver{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    // initializes the solver
    PositSolver();

    // initializes projects the points of the model in the 2D points dest, give the transform
    void project(Vector2fVector& dest);

    // computes the reprojection error and the jacobian of a model point
    // returns false if the point is outside the image plane
    bool errorAndJacobian(Eigen::Vector2f&  error, Matrix2_6f&  J, 
			  const Eigen::Vector3f& modelPoint, 
			  const Eigen::Vector2f& imagePoint,
			  bool rejectOutOfImage=true);

    // computes the hessian and the coefficient vector of the model points between imin and imax
    // it also computes the error and the number of inliers
    virtual void linearize(Matrix6f& H,Vector6f& b, 
			   float& error, int& inliers, int& inside,
			   size_t imin=0, size_t imax=std::numeric_limits<size_t>::max());    

    // does one round of optimization
    // updates the transform T, the error and the numver of inliers
    void oneRound();

    virtual ~PositSolver();
    Vector3fVector modelPoints;
    Vector2fVector imagePoints;

    std::vector<bool> inliersVector;
    Eigen::Isometry3f T; // position of the world w.r.t the camera
    Eigen::Matrix3f K;
    float imageRows, imageCols;
    float maxError;
    int inside;
    int inliers; 
    float error;
  };
}
