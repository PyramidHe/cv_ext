#include "cv_ext/cv_ext.h"

#include <boost/iterator/iterator_concepts.hpp>
#include <boost/tokenizer.hpp>
#include "boost/filesystem.hpp"
#include <boost/range/iterator_range.hpp>

// ....
using namespace std;
using namespace cv;
using namespace boost;
using namespace boost::filesystem;

bool readFileNamesFromFolder( const string& input_folder_name, vector< string >& names, int file_num_limit)
{
  names.clear();
  int ctr=0;
  if (!input_folder_name.empty())
  {
    path p(input_folder_name);
    for(auto& entry : make_iterator_range(directory_iterator(p), {}))
    {
      if(file_num_limit>0 && ctr>=file_num_limit)
        break;
      names.push_back(entry.path().string());
      ctr++;
    }
    std::sort(names.begin(), names.end());
    return true;
  }
  else
  {
    return false;
  }
}

void splitStringWithDelimiter(std::string input, std::string & delim, std::vector<std::string > & output)
{
  boost::char_separator<char> sep(delim.c_str());
  boost::tokenizer< boost::char_separator<char> > tok(input, sep);
  int vec_size = (int)std::distance(tok.begin(), tok.end());
  output.reserve(vec_size);
  for(boost::tokenizer< boost::char_separator<char> >::iterator beg = tok.begin(); beg != tok.end(); ++beg)
  {
    output.push_back(string(*beg));
  }
}

int main()
{
  double scale_factor = 4.0;
  string obj_name = "TEST";
  string input_folder = "/home/freelist/Desktop/Jetson_TX1-FC1_BK/automatica_dataset/" + obj_name + "/";
  string output_folder = "/home/freelist/Desktop/Jetson_TX1-FC1_BK/automatica_dataset/RESIZED_RECT/" + obj_name + "/";
  string left_file, right_file;

  // read file names from folder
  vector<string> file_names;
  readFileNamesFromFolder(input_folder, file_names, -1);

  cv_ext::PinholeCameraModel cam_models[2];
  cam_models[0].readFromFile("fs_c1_left.yml");
  cam_models[0].setSizeScaleFactor(scale_factor);

  cam_models[1].readFromFile("fs_c1_right.yml");
  cam_models[1].setSizeScaleFactor(scale_factor);

  cv::Mat stereo_r_mat, stereo_t_vec;
  cv_ext::read3DTransf("fs_c1_stereo.yml", stereo_r_mat, stereo_t_vec, cv_ext::ROT_FORMAT_MATRIX);

  Size img_size = cam_models[0].imgSize();

  cv_ext::StereoRectification stereo_rect;
  stereo_rect.setCameraParameters ( cam_models, stereo_r_mat, stereo_t_vec );
  stereo_rect.update();

  cv_ext::PinholeCameraModel rect_cam_models[2];
  stereo_rect.getCamModels(rect_cam_models);

  Mat img_pair ( Size ( 2*img_size.width, img_size.height ), cv::DataType<Vec3b>::type );
  Mat src_img[2], rect_img[2];
  int start_col = 0, w = img_size.width;
  for ( int k = 0; k < 2; k++, start_col += w )
    rect_img[k] = img_pair.colRange ( start_col, start_col + w );

  for(int i=0; i<file_names.size(); i+=2)
  {
    left_file = file_names[i];
    right_file = file_names[i+1];

    src_img[0] = imread ( left_file, cv::IMREAD_COLOR );
    src_img[1] = imread ( right_file, cv::IMREAD_COLOR );

    for ( int j = 0; j < 2; j++ )
      cv::resize(src_img[j], src_img[j], img_size);

    stereo_rect.rectifyImagePair ( src_img, rect_img );

    //get_img_filename
    vector<string> l_file_path_splitted, r_file_path_splitted;
    string delimiter = "/";
    splitStringWithDelimiter(left_file, delimiter, l_file_path_splitted);
    splitStringWithDelimiter(right_file, delimiter, r_file_path_splitted);
    string l_img_name = l_file_path_splitted[l_file_path_splitted.size()-1];
    string r_img_name = r_file_path_splitted[r_file_path_splitted.size()-1];

    string new_l_filepath = output_folder + l_img_name;
    string new_r_filepath = output_folder + r_img_name;

    cout << "Left New: " << new_l_filepath << endl;
    cout << "Right New: " << new_r_filepath << endl;

    imwrite(new_l_filepath, rect_img[0]);
    imwrite(new_r_filepath, rect_img[1]);
  }

  return 0;
}
