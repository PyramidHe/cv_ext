#include <omp.h>
#include "posit_solver_tangent.h"
#include "posit_solver_utils.h"
#include <iostream>

namespace DenseRGBDAligner {
  using namespace std;

  PositSolverTangent::PositSolverTangent(){
    pointTangentOmega = 1e-3;
    pointNormalOmega = 1;
    tangentOmega = 10;
  }
 
  void PositSolverTangent::project(Vector2fVector& destPoints, Vector2fVector& destTangents ){
    Eigen::Matrix3f KT = K*T.linear();
    Eigen::Vector3f Kt = K*T.translation();
    destPoints.resize(modelPoints.size());
    destTangents.resize(modelPoints.size());
    
    for (size_t i = 0; i<modelPoints.size(); i++){
      Eigen::Vector2f& dp=destPoints[i];
      Eigen::Vector2f& dt=destTangents[i];
      dp << -1, -1;
      dt << 0,0;
      const Eigen::Vector3f& p=modelPoints[i];
      Eigen::Vector3f pp=KT*p + Kt;
      if (pp.z()<0)
	continue;

      pp *= (1./pp.z());
      if (pp.x()<0 || pp.x()>imageCols ||
	  pp.y()<0 || pp.y()>imageRows)
	continue;
      dp=pp.head<2>();
      
      Eigen::Vector3f p1=p+modelTangents[i];
      Eigen::Vector3f pp1=KT*p1 + Kt;
      pp1 *= 1./pp1.z();
      dt.x()=pp1.x()-pp.x();
      dt.y()=pp1.y()-pp.y();
      dt.normalize();
    }
  }

  bool PositSolverTangent::errorAndJacobian(Eigen::Vector4f&  error, Matrix4_6f&  J, 
					    const Eigen::Vector3f& modelPoint, const Eigen::Vector3f& modelTangent, 
					    const Eigen::Vector2f& imagePoint, const Eigen::Vector2f& imageTangent){
 
     // compute the jacobian for the point part;
      Eigen::Vector2f pointError;
      Matrix2_6f J1;
      if (!PositSolver::errorAndJacobian(pointError, J1, modelPoint, imagePoint))
	return false;

      J.setZero();
      error.block<2,1>(0,0)=pointError;
      J.block<2,6>(0,0)=J1;


      // if no tangent defined zero this contribution
      if (modelTangent.squaredNorm()>0) {

	// obtain the point in the image from the error, by summing up the image point
	Eigen::Vector2f pp1=pointError+imagePoint;

	// compute the jacobian for the point part for the second point;
      	Eigen::Vector2f pp2;
	Matrix2_6f J2;
	PositSolver::errorAndJacobian(pp2, J2, modelPoint+modelTangent, Eigen::Vector2f(0,0), false);

	Eigen::Vector2f dt21=pp2-pp1; // this is the difference between the two projected points in the image
	float tn = dt21.norm();
	float itn = 1./tn;
	error.block<2,1>(2,0)=dt21*itn-imageTangent;
	
	// jacobian of the difference
	Matrix2_6f J21=J2-J1;
	
	// jacobian of the normalization
	/*
	  maxima code
	  f(x,y):=1/sqrt(x^2+y^2)*[x,y];
	  J:jacobian(f(x,y),[x,y]);

	  // simplifications
	  Js:ratsubst(n,sqrt(y^2+x^2), J);
	  -1./n^3 * (transpose([x,y]).[x,y]);
	  J2:-1./n^3 * (transpose([x,y]).[x,y] - matrix([n^2, 0],[0, n^2]));

	  // check
	  Js-J2;
	 */

	Eigen::Matrix2f Jn = dt21*dt21.transpose() - Eigen::Matrix2f::Identity()* (tn*tn);
	Jn*= -pow(itn,3);
	  
	// jacobian of the tangent = jacobian of the notrmalization * jacobian of the difference 
  	J.block<2,6>(2,0)=Jn*J21;
      }

      return true;
    }


  void PositSolverTangent::linearize(Matrix6f& H,Vector6f& b, 
				     float& error, int& inliers, int& inside,
			      size_t imin, size_t imax){
    
    imax = imax > modelPoints.size() ? modelPoints.size() : imax;
    H.setZero();
    b.setZero();
    error = 0;
    inliers = 0;
    inside = 0;
    Eigen::Vector4f e;
    Matrix4_6f J;
    Eigen::Matrix4f Omega;
    Omega.setIdentity();
    Omega.block<2,2>(2,2)=Eigen::DiagonalMatrix<float,2,2>(tangentOmega, tangentOmega);
    for (size_t i = imin; i<imax; i++){
      if (PositSolverTangent::errorAndJacobian(e,J,
			   modelPoints[i], modelTangents[i],
			   imagePoints[i], imageTangents[i])) {
	inside ++;
	// set the information matrix of the point
	// to be small along the tangent direction
	// and large along the normal direction
	const Eigen::Vector2f& t = imageTangents[i];
	Eigen::Matrix2f R;
	R << 
	  t.x() ,-t.y(),
	  t.y() , t.x();
	Omega.block<2,2>(0,0) = R*Eigen::DiagonalMatrix<float,2,2>(pointTangentOmega, pointNormalOmega)*R.transpose();

	float en = e.transpose()*Omega*e;
	float scale = 1;
	if (en>maxError){
	  scale  = maxError/en;
	  inliersVector[i]=false;
	} else {
	  inliers ++;
	  inliersVector[i]=true;
	}
	error += en;
	H.noalias() += J.transpose()*Omega*J*scale;
	b.noalias() += J.transpose()*Omega*e*scale;
      }
    }
  }
}
