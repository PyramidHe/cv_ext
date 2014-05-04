#include <cstdio>
#include <string>

#include "raster_object_model.h"

int main(int argc, char **argv)
{
  if( argc < 2 )
    fprintf(stderr,"Provide a DXF input file\n");

  cv::Mat r_vec(cv::Mat_<double>(3,1, 0.0)),
        t_vec(cv::Mat_<double>(3,1, 0.0));
    
  double fx = 517.30, fy = 516.50, 
        cx = 318.60, cy = 255.30;
        
  cv::Mat camera_matrix = (cv::Mat_<double>(3,3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
  cv::Mat dist_coeff = (cv::Mat_<double>(8,1) <<   -4.18023e-1, 5.07152440636e-1, 9.7214487e-4, 2.44e-5, -5.7843597214487474e-1, 
                        -2e-5, 4e-6, 1e-7);
  
  std::string dxf_file(argv[1]);
  RasterObjectModel obj_model;
  if(!obj_model.setDxfFile(dxf_file))
    return -1;
  
  RasterObjectModel::ModelProjectorPtr model_proj( new RasterObjectModel::ModelProjector( 
    camera_matrix, 640,480, dist_coeff ));
//   
//   obj_model.drawModel();
//   
  
  
//   cv::Mat debug_img = cv::Mat(cv::Size_<int>(1500,1000), 
//                               cv::DataType<cv::Vec3b>::type, CV_RGB( 0,0,0));
//   
//   dimeInput dxf_in;
//   if (!dxf_in.setFile(dxf_file)) 
//   {
//     fprintf(stderr,"Error opening file for reading: %s\n", dxf_file);
//     return -1;
//   }
// 
//   /* Try reading the file */
//   dimeModel dxf_model;
// 
//   if (!dxf_model.read(&dxf_in)) 
//   {
//     fprintf(stderr,"DXF read error in line: %d\n", dxf_in.getFilePosition());
//     return -1;
//   }
//   
//   int n_layers = dxf_model.getNumLayers(),
//       n_records = dxf_model.countRecords(),
//       n_section = dxf_model.getNumSections();
//   
//   printf("getNumLayers() : %d countRecords() : %d getNumSections() : %d\n",
//          n_layers, n_records, n_section);
// 
//   for(int i = 0; i < n_section; i++)
//   {
//     dimeSection *dxf_section = dxf_model.getSection(i);
//     printf("%s\n",dxf_section->getSectionName());
//   }
//   
//   dimeEntitiesSection *entity_sec = (dimeEntitiesSection*)dxf_model.findSection("ENTITIES");
//   
//   int n_entities = entity_sec->getNumEntities();
//   for(int i = 0; i < n_entities; i++)
//   {
//     dimeEntity *entity = entity_sec->getEntity(i);
//     std::string ent_name(entity->getEntityName());
//     
//     if(!ent_name.compare("LINE"))
//     {
//       dimeLine *line_entity = dynamic_cast<dimeLine*>(entity);
//       if( line_entity )
//       {
//         const dimeVec3f &c0 = line_entity->getCoords(0),
//                         &c1 = line_entity->getCoords(1);
//         printf("LINE : ");
//         c0.print();
//         printf(" ");
//         c1.print();
//         printf("\n");
//         cv::Point2i p0(round(c0.x*5) + 750, round(c0.y*5) + 500),
//                     p1(round(c1.x*5) + 750, round(c1.y*5) + 500);
//         cv::line(debug_img, p0, p1, CV_RGB( 255,0,0 ));
//       }
//     }
//     else if(!ent_name.compare("CIRCLE"))
//     {
//       dimeCircle *circle_entity = dynamic_cast<dimeCircle*>(entity);
//       if( circle_entity )
//       {
//         const dimeVec3f &center = circle_entity->getCenter();
//         float radius = circle_entity->getRadius();
//         printf("CIRCLE : center = ");
//         center.print();
//         printf("radius=%f", radius);
//         cv::Point2i c(round(center.x*5) + 750, round(center.y*5) + 500);
//         cv::circle(debug_img, c, round(radius*5), CV_RGB( 255,0,0 ));
//       }
//     }
//     else if(!ent_name.compare("ARC"))
//     {
//       dimeArc *arc_entity = dynamic_cast<dimeArc*>(entity);
//       if( arc_entity )
//       {
//         const dimeVec3f &center = arc_entity->getExtrusionDir();
//         printf("ARC : center=");
//         center.print();
//         printf("radius=%f start ang = %f end ang = %f", 
//               arc_entity->getRadius(),
//               arc_entity->getStartAngle(),
//               arc_entity->getEndAngle()
//               );
//         cv::Point2i c(round(center.x*5) + 750, round(center.y*5) + 500);
//         cv::ellipse(debug_img, c, cv::Size_<int>(round(arc_entity->getRadius()*5), round(arc_entity->getRadius()*5)), 0, 
//                     arc_entity->getStartAngle(), arc_entity->getEndAngle(), CV_RGB( 255,0,0 ));
//       }
//     }
//   }
//   cv_ext::showDebugImage(debug_img, "tesx_dxf");
  return 0;
}

