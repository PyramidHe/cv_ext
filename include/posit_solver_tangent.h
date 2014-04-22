#pragma once
#include <iostream>
#include <unistd.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <Eigen/StdVector>
#include <vector>
#include "posit_solver.h"

namespace DenseRGBDAligner {
  typedef Eigen::Matrix<float, 4, 6> Matrix4_6f;

  struct PositSolverTangent: public PositSolver{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    PositSolverTangent();

    // initializes projects the points of the model in the 2D points dest, give the transform
    void project(Vector2fVector& destPoints, Vector2fVector& destTangents);


    // computes the reprojection error and the jacobian of a model point and its normalized tangent
    bool errorAndJacobian(Eigen::Vector4f&  error, Matrix4_6f&  J, 
			  const Eigen::Vector3f& modelPoint, const Eigen::Vector3f& modelTangent, 
			  const Eigen::Vector2f& imagePoint, const Eigen::Vector2f& imageTangent);

    // computes the hessian and the coefficient vector of the model points between imin and imax
    // it also computes the error and the number of inliers
    virtual void linearize(Matrix6f& H,Vector6f& b, 
			   float& error, int& inliers, int& inside,
			   size_t imin=0, size_t imax=std::numeric_limits<size_t>::max());    

    Vector3fVector modelTangents;
    Vector2fVector imageTangents;
    float pointTangentOmega, pointNormalOmega;
    float tangentOmega;
  };
}
