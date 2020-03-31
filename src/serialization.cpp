#include "cv_ext/serialization.h"
#include "cv_ext/conversions.h"

#include <stdexcept>

using namespace std;
using namespace cv;
using namespace cv_ext;

string cv_ext::generateYAMLFilename ( const string& filename )
{
  int pos1 = filename.length() - 4, pos2 = filename.length() - 5;
  string ext_str1 = filename.substr ((pos1 > 0)?pos1:0);
  string ext_str2 = filename.substr ((pos2 > 0)?pos2:0);

  if( ext_str1.compare(".yml") && ext_str2.compare(".yaml") &&
      ext_str1.compare(".YML") && ext_str2.compare(".YAML") )
    return filename + ".yml";
  else 
    return filename;
}

void cv_ext::read3DTransf( string filename, Mat &rotation,
                           Mat &translation, RotationFormat rf )
{
  string yml_filename = generateYAMLFilename(filename);

  YAML::Node in_node = YAML::LoadFile(filename);

  int r_rows = in_node["rotation"]["rows"].as<int>();
  int r_cols = in_node["rotation"]["cols"].as<int>();
  int t_rows = in_node["translation"]["rows"].as<int>();
  int t_cols = in_node["translation"]["cols"].as<int>();
  YAML::Node r_data = in_node["rotation"]["data"];
  YAML::Node t_data = in_node["translation"]["data"];

  Mat_<double> r(r_rows, r_cols), t(t_rows, t_cols);
  // fill r
  for (int i=0; i<r_rows; ++i)
    for (int j=0; j<r_cols; ++j)
      r.at<double>(i,j) = r_data[j * (i + 1)].as<double>();
  // fill t
  for (int i=0; i<t_rows; ++i)
    for (int j=0; j<t_cols; ++j)
      t.at<double>(i,j) = t_data[j * (i + 1)].as<double>();

  switch( rf )
  {
    case ROT_FORMAT_MATRIX:

      if( r.rows == 3 && r.cols == 3 )
        rotation = r;
      else if( r.rows == 3 && r.cols == 1 )
        exp2RotMat<double>(r, rotation);
      else if( r.rows == 1 && r.cols == 3 )
      {
        cv::transpose(r,r);
        exp2RotMat<double>(r, rotation);
      }
      else
        throw runtime_error("read3DTransf() : invalid file format");

      break;

    case ROT_FORMAT_AXIS_ANGLE:

      if( r.rows == 3 && r.cols == 1 )
        rotation = r;
      else if( r.rows == 1 && r.cols == 3 )
        cv::transpose(r,rotation);
      else if( r.rows == 3 && r.cols == 3 )
        rotMat2Exp<double>(r, rotation );
      else
        throw runtime_error("read3DTransf() : invalid file format");

      break;
  }

  if( t.rows == 3 && t.cols == 1 )
    translation = t;
  else if( t.rows == 1 && t.cols == 3 )
    cv::transpose(t,translation);
  else
    throw runtime_error("read3DTransf() : invalid file format");
}

YAML::Emitter& operator << (YAML::Emitter& out, const cv::Mat& v)
{
  out << YAML::Key << "rows";
  out << YAML::Value << v.rows;
  out << YAML::Key << "cols";
  out << YAML::Value << v.cols;
  out << YAML::Key << "dt";
  out << YAML::Value << 'd';
  out << YAML::Key << "data";
  out << YAML::Value;
  out << YAML::Flow;
  out << YAML::BeginSeq;
  for (int r=0; r<v.rows; ++r)
    for (int c=0; c<v.cols; ++c)
       out << v.at<double>(r,c);
  out << YAML::EndSeq;
  return out;
}

YAML::Emitter& operator << (YAML::Emitter& out, const std::pair<cv::Mat, cv::Mat>& m)
{
  out << YAML::BeginMap;
  out << YAML::Key << "rotation";
  out << YAML::Value;
  out << YAML::BeginMap;
  out << m.first;
  out << YAML::EndMap;
  out << YAML::Key << "translation";
  out << YAML::Value;
  out << YAML::BeginMap;
  out << m.second;
  out << YAML::EndMap;
  out << YAML::EndMap;
}

void cv_ext::write3DTransf( string filename, const Mat &rotation,
                            const Mat &translation )
{
  if( !( rotation.rows == 3 && rotation.cols == 3 ) &&
      !( rotation.rows == 3 && rotation.cols == 1 ) &&
      !( rotation.rows == 1 && rotation.cols == 3 ) )
    throw invalid_argument("write3DTransf() : invalid file format");

  if( !( translation.rows == 3 && translation.cols == 1 ) &&
      !( translation.rows == 1 && translation.cols == 3 ) )
    throw invalid_argument("write3DTransf() : invalid file format");

  string yml_filename = generateYAMLFilename(filename);

  YAML::Emitter out_node;
  out_node << std::pair<cv::Mat, cv::Mat>(rotation, translation);

  std::ofstream out(yml_filename);
  out << out_node.c_str();
  out.close();
}