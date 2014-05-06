#ifndef RASTER_OBJECT_MODEL_H
#define RASTER_OBJECT_MODEL_H

#include <boost/shared_ptr.hpp>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include "scene_projector.h"

class RasterObjectModel
{
public:
  
  typedef cv_ext::SceneProjector< cv::Point3f, cv::Point2f > ModelProjector;
  typedef boost::shared_ptr< ModelProjector > ModelProjectorPtr;
  
  RasterObjectModel();
  ~RasterObjectModel(){};

  enum UoM{ MILLIMETER = 1000, CENTIMETER = 100, METER = 1 };
    
  bool setDxfFile( const std::string &dxf_filename );
  void drawModel();

  UoM getDxfUnitOfMeasure() { return unit_meas_; };
  cv::Point3f getOrigOffset(){ return orig_offset_; }
  float getStepMeters(){ return step_; };
  
  /**
   * @brief Get a pointer to the used projector object used to project the raster points to an
   *        image plane
   */
  ModelProjectorPtr getProjector(){ return proj_ptr_; }
  
  void setDxfUnitOfMeasure( UoM val ) { unit_meas_ = val; };
  void setOrigOffset( cv::Point3f offset ){ orig_offset_ = offset; }
  void setStepMeters( float s ){ step_ = s; };
  
  /**
   * @brief Provide a pointer to the projector object used to project the raster points to an
   *        image plane
   * 
   * @param projector Pointer to the projector object.
   */
  void setProjector( ModelProjectorPtr  projector ) { proj_ptr_ = projector; };
  
  const std::vector<cv::Point3f> &getPoints(){ return pts_; };
  const std::vector<cv::Point3f> &getNormals() { return normals_;};
  
  void projectRaster( const cv::Mat &r_vec, const cv::Mat &t_vec, 
                      std::vector<cv::Point2f> &raster_pts,
                      bool discard_occlusions = false ) const;
  void projectRaster( const Eigen::Matrix4d &transformation, std::vector<cv::Point2f> &raster_pts,
                      bool discard_occlusions = false ) const;
                      
  void projectRasterWithNormals( const cv::Mat &r_vec, const cv::Mat &t_vec, 
                                 std::vector<cv::Point2f> &raster_pts,
                                 std::vector<float> &normal_directions, 
                                 bool discard_occlusions = false ) const;          
  void projectRasterWithNormals( const Eigen::Matrix4d &transformation, 
                                    std::vector<cv::Point2f> &raster_pts,
                                    std::vector<float> &normal_directions, 
                                    bool discard_occlusions = false ) const;
                                    
private:

  void computeRaster();
  
  inline void discretizeLine( cv::Point3f &p0, cv::Point3f &p1 );
  inline void discretizeCircleArc( cv::Point3f &center, float radius, float start_ang, float end_ang );
  inline void discretizeEllipseArc( cv::Point3f &center, cv::Point3f &major_axis_ep, 
                                    float minor_major_ratio, float start_ang, float end_ang );
  
  /* Pimpl idiom */
  class CadModel; 
  boost::shared_ptr< CadModel > cad_ptr_;
  ModelProjectorPtr proj_ptr_;
  std::vector<cv::Point3f> pts_;
  std::vector<cv::Point3f> normals_;
  std::vector<cv::Point3f> d_pts_;
  UoM unit_meas_;
  cv::Point3f orig_offset_;
  double step_;
  double epsilon_;
};

#endif // RASTER_OBJECT_MODEL_H
