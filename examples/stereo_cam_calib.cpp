#include <iostream>
#include <sstream>
#include <string>
#include <ctime>
#include <boost/program_options.hpp>

#include <opencv2/opencv.hpp>
#include <cv_ext/cv_ext.h>

#include "apps_utils.h"

using namespace std;
using namespace cv;
namespace po = boost::program_options;

void writeTextBlock( Mat &img, const string &text, const Point &pos, Scalar color = Scalar(0,255,0),
                     double font_size = 1.5 )
{
  putText(img, text, pos, CV_FONT_HERSHEY_PLAIN, font_size, Scalar(0,0,0), 2, 8);
  putText(img, text, pos, CV_FONT_HERSHEY_PLAIN, font_size, color, 1, 8);
}

int main(int argc, char **argv)
{

  string app_name( argv[0] ), imgs_folder_name[2], model_filename[2];
  bool show_rectified = false, precomputed_intrinsics = true;

  po::options_description desc ( "OPTIONS" );
  desc.add_options()
  ( "help,h", "Print this help messages" )
  ( "f0", po::value<string > ( &imgs_folder_name[0] )->required(),
    "Camera 0 input images folder path" )
  ( "f1", po::value<string > ( &imgs_folder_name[1] )->required(),
    "Camera 1 input images folder path" )
  ( "c0", po::value<string > ( &model_filename[0] ),
    "Camera 0 model filename" )
  ( "c1", po::value<string > ( &model_filename[1] ),
    "Camera 1 model filename" )
  ( "show_rectified,r", "Show rectified pairs" );

  po::variables_map vm;
  try
  {
    po::store ( po::parse_command_line ( argc, argv, desc ), vm );

    if ( vm.count ( "help" ) )
    {
      cout << "USAGE: "<<app_name<<" OPTIONS"
                << endl << endl<<desc;
      return 0;
    }

    if( !vm.count ( "c0" ) || !vm.count ( "c1" ) )
      precomputed_intrinsics = false;
    
    if ( vm.count ( "show_rectified" ) )
      show_rectified = true;

    po::notify ( vm );
  }
  catch ( boost::program_options::required_option& e )
  {
    cerr << "ERROR: " << e.what() << endl << endl;
    return -1;
  }
  catch ( boost::program_options::error& e )
  {
    cerr << "ERROR: " << e.what() << endl << endl;
    return -1;
  }

  for( int k = 0; k < 2; k++ )
    cout << "Loading camera "<<k<<" images from folder : "<<imgs_folder_name[k]<< endl;
  if( precomputed_intrinsics )
    for( int k = 0; k < 2; k++ )
      cout << "Loading camera "<<k<<" model from file : "<<model_filename[k]<< endl;
  else
  {
    cout << "Intrinsics will automatically computed"<< endl;
    cout << "WARNING : this is a bad idea, you should calibrate each camera using CameraCalibration"
         <<" and then calibrate the stereo pair using StereoCameraCalibration"<< endl;
  }

  vector<string> filelist[2];
  if( !readFileNamesFromFolder ( imgs_folder_name[0], filelist[0] ) ||
      !readFileNamesFromFolder ( imgs_folder_name[1], filelist[1] ) )
  {
    cerr<<"Wrong or empty folders"<<endl;
    exit(EXIT_FAILURE);      
  }

  if( filelist[0].size() != filelist[1].size() )
  {
    cerr<<"Images folder should contain the same number of images, in the same order"<<endl;
    exit(EXIT_FAILURE);      
  } 
  cv_ext::StereoCameraCalibration calib;
  calib.setUseChessboardWhiteCircle(true);
  calib.setBoardSize(Size(8,6));
  calib.setSquareSize(0.04);
  calib.setPyramidNumLevels(2);
  if( precomputed_intrinsics )
  {
    vector< cv_ext::PinholeCameraModel > cam_models(2);
    for( int k = 0; k < 2; k++ )
      cam_models[k].readFromFile(model_filename[k]);
  }
  
  cout << "Loading images and extracting corners ..."<<endl;
  
  for( int i = 0; i < filelist[0].size(); i++ )
  {
    string fn[2];
    for( int k = 0; k < 2; k++ )
      fn[k] = filelist[k][i];
    
    calib.addImagePairFiles(fn);
  }
  
  cout << "...done"<<endl;
  
  if( !calib.numImagePairs() )
  {
    cerr<<"Unable to load images or to extract corners, exiting"<<endl;
    exit(EXIT_FAILURE);
  }
  
  bool update_img = true, time_to_exit = false;
  int pair_idx = 0;
  cv_ext::BasicTimer timer;
  Point text_org_guide_01 (20, 20), text_org_guide_11(20, 40), 
        text_org_info_01 (20, 60), text_org_info_11 (20, 80);
  
  string quick_guide_01("N : next pair;   P : prev pair;   [SPACE]: active/deactivate pair;"),
         quick_guide_11("C : perform calibration;   S : save parameters;   [ESC]: exit.");

  double epi_error = numeric_limits<double>::infinity();
  
  Size img_size = calib.imagesSize();
  // Pre-alloc all the display images (just to avoid to reallocate at each iteration )
  Mat corners_img_pair(Size(2*round(0.5*img_size.width), round(0.5*img_size.height)), cv::DataType<Vec3b>::type ),
      corner_dist_pair(Size(2*round(0.5*img_size.width), round(0.5*img_size.height)), cv::DataType<float>::type ), 
      corner_dist_rgb_pair(Size(2*round(0.5*img_size.width), round(0.5*img_size.height)), cv::DataType<Vec3b>::type );
  Mat corners_img[2], corner_dist[2], corner_dist_rgb[2];
  int start_col = 0, w = round(0.5*img_size.width);
  for( int k = 0; k < 2; k++, start_col += w )
  {
    corners_img[k] = corners_img_pair.colRange(start_col, start_col + w);
    corner_dist[k] = corner_dist_pair.colRange(start_col, start_col + w);
    corner_dist_rgb[k] = corner_dist_rgb_pair.colRange(start_col, start_col + w);
  }
  
  while ( !time_to_exit )
  {
    if( update_img )
    {
      calib.getCornersImagePair(pair_idx,corners_img, 2);
      stringstream info_01, info_11;
      info_01<<"Pair "<<pair_idx<<"/"<<calib.numImagePairs()<<"; epipolar error : "
             <<calib.getEpipolarError(pair_idx);
      
      if( !calib.isImagePairActive(pair_idx) )
      {
        info_01<<" - INACTIVE";
        corners_img_pair *= 0.1;
      }
      
      info_11<<"# used for calibartion : "<<calib.numActiveImagePairs()
             <<"; global epipolar error : "<<epi_error;

      writeTextBlock(corners_img_pair, quick_guide_01, text_org_guide_01);
      writeTextBlock(corners_img_pair, quick_guide_11, text_org_guide_11);
      writeTextBlock(corners_img_pair, info_01.str(), text_org_info_01, Scalar(0,0,255));
      writeTextBlock(corners_img_pair, info_11.str(), text_org_info_11, Scalar(0,0,255));
      imshow("Current corners", corners_img_pair);

      calib.getCornersDistribution(25, corner_dist, 2);
      for( int k = 0; k < 2; k++ )
      {
        double min_val, max_val;
        cv::minMaxLoc(corner_dist[k], &min_val, &max_val );
        cv_ext::mapMat2RGB<float>(corner_dist[k], corner_dist_rgb[k], max_val );
      }
      imshow("Global corners distribution", corner_dist_rgb_pair);
      update_img = false;
    }
    
    switch( cv_ext::waitKeyboard() )
    {
      case 'n':
      case 'N':
        if( ++pair_idx >= calib.numImagePairs() )
          pair_idx = 0;
        update_img = true;
        break;
      
      case 'p':
      case 'P':
        if( --pair_idx < 0 ) 
          pair_idx = calib.numImagePairs() - 1;
        update_img = true;
        break;
      case ' ':
        calib.setImagePairActive( pair_idx, !calib.isImagePairActive(pair_idx) );
        update_img = true;
        break;
      case 'c':
      case 'C':
        cout << endl<< "Calibrating ..." << endl;
        timer.reset();
        cout << "Average epipolar error :" << (epi_error = calib.calibrate()) << endl;
        cout << "Time elapsed: " << timer.elapsedTimeMs() << endl;
        update_img = true;
       break;

      case 's':
         cerr<<"Sava parameters not yet implemented!";
         break;
      case 27:
        time_to_exit = true;
        break;
    }
  }
  
//   if ( show_rectified && epi_error != numeric_limits<double>::infinity() )
//   {
//     cv::destroyWindow("Current corners");
//     cv::destroyWindow("Global corners distribution");
//     
//     quick_guide_01 = string("N : next image;   P : prev image;   [ESC]: exit.");
//     pair_idx = 0;
//     update_img = true, time_to_exit = false;
//     
//     while ( !time_to_exit )
//     {
//       if(update_img)
//       {
//         Mat und_img;
//         calib.getUndistortedImage(pair_idx,und_img,2);
//         writeTextBlock(und_img, quick_guide_01, text_org_guide_01);
//         imshow("Undistorted image", und_img );
//       }
//       
//       switch( cv_ext::waitKeyboard() )
//       {
//        case 'n':
//        case 'N':
//          if( ++pair_idx >= calib.numImages() )
//            pair_idx = 0;
//          update_img = true;
//          break;
//       
//         case 'p':
//         case 'P':
//           if( --pair_idx < 0 ) 
//             pair_idx = calib.numImages() - 1;
//           update_img = true;
//           break;
//         case 27:
//           time_to_exit = true;
//           break;
//       }
//     }
//   }
  
  return 0;
}
