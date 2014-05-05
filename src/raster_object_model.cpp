#include <iostream>
#include <boost/concept_check.hpp>

#include <dime/Input.h>
#include <dime/Output.h>
#include <dime/Model.h>
#include <dime/sections/Section.h>
#include <dime/sections/EntitiesSection.h>
#include <dime/entities/Entity.h>
#include <dime/entities/Line.h>
#include <dime/entities/Circle.h>
#include <dime/entities/Arc.h>
#include <dime/entities/Ellipse.h>

#include "raster_object_model.h"

#include "debug_tools.h"

/* TODO
 * 
 * Implement discretizeEllipseArc() (and actually function for the other entities)
 */
class RasterObjectModel::CadModel 
{
public:
  CadModel(){};
  ~CadModel(){};
  dimeModel dxf_model;
};

RasterObjectModel::RasterObjectModel() : 
  unit_meas_( MILLIMETER ),
  orig_offset_(0.0f, 0.0f, 0.0f),
  step_(0.001),
  epsilon_(1e-6)
{
  cad_ptr_ = boost::shared_ptr< CadModel > ( new CadModel () );
  // (Dummy) default scene projector
  proj_ptr_ = ModelProjectorPtr( new ModelProjector( cv::Mat::eye(3, 3, cv::DataType<uchar>::type), 
                                                     640,480));
}

bool RasterObjectModel::setDxfFile( const std::string &dxf_filename )
{
  dimeInput dxf_in;
  if (!dxf_in.setFile(dxf_filename.data())) 
  {
    std::cerr<<"Error opening file for reading: "<<dxf_filename<<std::endl;
    return false;
  }

  /* Try reading the file */
  if (!cad_ptr_->dxf_model.read(&dxf_in)) 
  {
    std::cerr<<"DXF read error in line: "<<dxf_in.getFilePosition()<<std::endl;
    return false;
  }
  computeRaster();
  return true;
}
    
void RasterObjectModel::projectRaster( const cv::Mat &r_vec, const cv::Mat &t_vec, 
                                       std::vector<cv::Point2f> &raster_pts,
                                       bool discard_occlusions ) const
{    
  if( discard_occlusions )
    throw std::invalid_argument("RasterObjectModel::Sorry, discard occlusion option not yet implemented");
  
  proj_ptr_->setTransformation( r_vec, t_vec );
  proj_ptr_->projectPoints( pts_, raster_pts );
}

void RasterObjectModel::projectRaster( const Eigen::Matrix4d &transformation, 
                                       std::vector<cv::Point2f> &raster_pts,
                                       bool discard_occlusions ) const
{
  cv::Mat r_vec, t_vec;
  cv_ext::transfMat2Exp<double>( transformation, r_vec, t_vec );
  projectRaster( r_vec, t_vec, raster_pts, discard_occlusions );
}

void RasterObjectModel::projectRasterWithNormals( const cv::Mat &r_vec, const cv::Mat &t_vec, 
                                                  std::vector<cv::Point2f> &raster_pts,
                                                  std::vector<float> &normal_directions, 
                                                  bool discard_occlusions ) const
{
  if( discard_occlusions )
    throw std::invalid_argument("RasterObjectModel::Sorry, discard occlusion option not yet implemented");
  
  std::vector<cv::Point2f> d_raster_pts;
  
  proj_ptr_->setTransformation( r_vec, t_vec );
  proj_ptr_->projectPoints( pts_, raster_pts );
  proj_ptr_->projectPoints( d_pts_, d_raster_pts );
  
  int pts_size = pts_.size();
  normal_directions.resize(pts_size);
  
  for( int i = 0; i < pts_size; i++)
  {
    // Check if the point has been correclty projected inside the image
    if( raster_pts[i].x != -1 && d_raster_pts[i].x != -1)
    {
      cv::Point2f diff(d_raster_pts[i] - raster_pts[i]);
      if( diff.x )
      {
        float n_dir = atan( diff.y/diff.x ) + M_PI/2;
        if( n_dir > M_PI/2 )
          n_dir -= M_PI;
        normal_directions[i] = n_dir;
      }
      else
        normal_directions[i] = 0;
    }
    else
      raster_pts[i] = cv::Point2f(-1,-1);
  }
}

void RasterObjectModel::projectRasterWithNormals( const Eigen::Matrix4d &transformation, 
                                                  std::vector<cv::Point2f> &raster_pts,
                                                  std::vector<float> &normal_directions, 
                                                  bool discard_occlusions ) const
{
  cv::Mat r_vec, t_vec;
  cv_ext::transfMat2Exp<double>( transformation, r_vec, t_vec );
  projectRasterWithNormals( r_vec, t_vec, raster_pts, normal_directions, discard_occlusions );
}

void RasterObjectModel::computeRaster()
{
  pts_.clear();
  normals_.clear();
  dimeEntitiesSection *entity_sec = (dimeEntitiesSection*)cad_ptr_->dxf_model.findSection("ENTITIES");
  if( entity_sec == NULL )
    return;
  
  float multiplier = 1.0f/unit_meas_;
  // TODO Check size in advance!!
  cv::Mat debug_img = cv::Mat(cv::Size_<int>(1500,1000), 
                              cv::DataType<cv::Vec3b>::type, CV_RGB( 0,0,0));
  
  int n_entities = entity_sec->getNumEntities();
  for(int i = 0; i < n_entities; i++)
  {
    dimeEntity *entity = entity_sec->getEntity(i);
    const std::string ent_name(entity->getEntityName());
    
    if(!ent_name.compare("LINE"))
    {
      dimeLine *line_entity = dynamic_cast<dimeLine*>( entity );
      if( line_entity )
      {
        const dimeVec3f &c0 = line_entity->getCoords(0),
                        &c1 = line_entity->getCoords(1);
                        
        cv::Point3f p0(c0.x, c0.y, c0.z),
                    p1(c1.x, c1.y, c1.z);
        p0 *= multiplier; p1 *= multiplier;
        p0 += orig_offset_; p1 += orig_offset_; 
        
        discretizeLine(p0, p1);
      }
    }
    else if(!ent_name.compare("CIRCLE"))
    {
      dimeCircle *circle_entity = dynamic_cast<dimeCircle*>(entity);
      if( circle_entity )
      {
        const dimeVec3f &c = circle_entity->getCenter();
        cv::Point3f center(c.x, c.y, c.z);
        center *= multiplier;
        center += orig_offset_;
        float radius = multiplier*circle_entity->getRadius();
        discretizeCircleArc( center, radius, 0, 2*M_PI );
      }
    }
    else if(!ent_name.compare("ARC"))
    {
      dimeArc *arc_entity = dynamic_cast<dimeArc*>(entity);
      if( arc_entity )
      {
        const dimeVec3f &c = arc_entity->getExtrusionDir();
        cv::Point3f center(c.x, c.y, c.z);
        center *= multiplier;
        center += orig_offset_;
        float radius = multiplier*arc_entity->getRadius(), 
              s_ang = M_PI*arc_entity->getStartAngle()/180,
              e_ang = M_PI*arc_entity->getEndAngle()/180;
        discretizeCircleArc( center, radius, s_ang, e_ang );
      }
    }
    else if(!ent_name.compare("ELLIPSE"))
    {
      dimeEllipse *ellipse_entity = dynamic_cast<dimeEllipse*>(entity);
      if( ellipse_entity )
      {
        const dimeVec3f &c = ellipse_entity->getCenter(),
                        &ep = ellipse_entity->getMajorAxisEndpoint();
        cv::Point3f center(c.x, c.y, c.z), major_axis_ep(ep.x, ep.y, ep.z);
                    
        center *= multiplier;
        center += orig_offset_;
        major_axis_ep *= multiplier;
        major_axis_ep += orig_offset_;
        
        float minor_major_ratio = ellipse_entity->getMinorMajorRatio(), 
              s_ang = M_PI*ellipse_entity->getStartParam()/180,
              e_ang = M_PI*ellipse_entity->getEndParam()/180;
              
        discretizeEllipseArc( center, major_axis_ep, minor_major_ratio, s_ang, e_ang );
      }
    }
  }
}

inline void RasterObjectModel::discretizeLine( cv::Point3f &p0, cv::Point3f &p1 )
{
  cv::Point3f dir = p1 - p0;
  float dist = sqrt(dir.dot(dir));
  if(!dist)
    return;
    
  int n_steps = dist/step_;
  float dist_step = 1.0/n_steps;
  float eps_step = epsilon_/dist;
  
//   // Push at least the first point
//   pts_.push_back(p0);
//   d_pts_.push_back(p0 + eps_step*dir);
  
  for(int i = 0; i <= n_steps; i++)
  {
    pts_.push_back(p0 + (i*dist_step)*dir);
    d_pts_.push_back(p0 + (i*(dist_step + eps_step))*dir);
  }
}

inline void RasterObjectModel::discretizeCircleArc( cv::Point3f &center, float radius,
                                                    float start_ang, float end_ang )
{
  float ang_step = step_/radius, ang_eps = epsilon_/radius;
  
  if(start_ang == end_ang)
    return;
  else if(start_ang > end_ang)
  {
    float tmp_ang = start_ang;
    start_ang = end_ang;
    end_ang = tmp_ang;
  }
  float ang = start_ang;
  int n_ang_step = (end_ang - start_ang)/ang_step;
  
//   // Push at least the first point
//   cv::Point3f p(radius*cos(ang),radius*sin(ang), 0), 
//               dp(radius*cos(ang + ang_eps),radius*sin(ang + ang_eps), 0);
//   pts_.push_back(p + center);
//   d_pts_.push_back(dp + center);
//   ang += ang_step;
  
  for(int i = 0; i <= n_ang_step; i++)
  {
    cv::Point3f p (radius*cos(ang),radius*sin(ang), 0), 
                dp(radius*cos(ang + ang_eps),radius*sin(ang + ang_eps), 0);
    pts_.push_back(p + center);
    d_pts_.push_back(dp + center);
    ang += ang_step;
  }
}

inline void RasterObjectModel::discretizeEllipseArc( cv::Point3f &center, cv::Point3f &major_axis_ep, 
                                                     float minor_major_ratio, float start_ang, float end_ang )
{

  throw "RasterObjectModel::discretizeEllipseArc() Implement me!!";
  
// int ModelEntityEllipseArc::ComputeRaster(vector<Vector3>* raster, int startindex, double scale)
// {
//         int steps = (double)GetLength() * scale;
//         double rads = (d_AngleEnd - d_AngleStart);
//         double step = rads / steps;
// 
//         double a = GetRadiusX();
//         double b = GetRadiusY();
// 
//         for (double angle = d_AngleStart; angle <= d_AngleEnd; angle += step)
//         {
//                 double x = cos(angle);
//                 double y = sin(angle);
//                 raster->push_back((o_XAxis - o_Center) * x + (o_YAxis - o_Center) * y + o_Center);
//                 startindex++;
//         }
// 
//         return startindex;
// }

}