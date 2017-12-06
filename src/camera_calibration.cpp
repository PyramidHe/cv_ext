#include "cv_ext/camera_calibration.h"
#include "cv_ext/image_pyramid.h"

#include <iostream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <stdexcept>
#include <boost/filesystem.hpp>
#include <boost/algorithm/string.hpp>
#include <uuid/uuid.h>

using namespace cv;
using namespace std;
using namespace cv_ext;
using namespace boost::filesystem;

static const std::string cache_folder_basename(".camera_calibration_cache_");
static const std::string cache_file_basename("camera_calibration_file_");
  
static void calcBoardCornerPositions ( vector<Point3f>& object_points, Size board_size, float square_size )
{
  for ( int i = 0; i < board_size.height; ++i )
    for ( int j = 0; j < board_size.width; ++j )
      object_points.push_back ( Point3f ( float ( j*square_size ), float ( i*square_size ), 0 ) );
}

static bool findChessboardCornersPyr( Mat img, Size board_size, vector<Point2f> &img_pts,
                                      int pyr_num_levels, bool has_white_circle )
{
  bool corners_found = false;
  ImagePyramid img_pyr;
  img_pyr.buildGaussianPyrFromImage(img, pyr_num_levels, -1, false );
  if( findChessboardCorners ( img_pyr[pyr_num_levels - 1], board_size, img_pts,
                              CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_FAST_CHECK | CALIB_CB_NORMALIZE_IMAGE ) )
  {
    corners_found = true;

    if( has_white_circle )
    {
      // Look for the white circle in the pattern corresponding to the origin of the reference frame
      vector<Point2f> square_pts(4), square_img_pts(4), test_pts(5), test_img_pts(5);

      square_pts[0] = Point2f(0.0f, 0.0f);
      square_pts[1] = Point2f(1.0f, 0.0f);
      square_pts[2] = Point2f(0.0f, 1.0f);
      square_pts[3] = Point2f(1.0f, 1.0f);

      square_img_pts[0] = img_pts[0];
      square_img_pts[1] = img_pts[1];
      square_img_pts[2] = img_pts[board_size.width];
      square_img_pts[3] = img_pts[board_size.width + 1];

      Mat h1 = getPerspectiveTransform(square_pts, square_img_pts);

      int n_pts = img_pts.size();
      square_img_pts[0] = img_pts[n_pts - board_size.width - 2];
      square_img_pts[1] = img_pts[n_pts - board_size.width - 1];
      square_img_pts[2] = img_pts[n_pts - 2];
      square_img_pts[3] = img_pts[n_pts - 1];

      Mat h2 = getPerspectiveTransform(square_pts, square_img_pts);

      test_pts[0] = Point2f(0.5f, 0.5f);
      test_pts[1] = Point2f(0.6f, 0.5f);
      test_pts[2] = Point2f(0.4f, 0.5f);
      test_pts[3] = Point2f(0.5f, 0.6f);
      test_pts[4] = Point2f(0.5f, 0.4f);

      Mat debug_img;
      cvtColor(img_pyr[pyr_num_levels - 1], debug_img, cv::COLOR_GRAY2BGR);

      perspectiveTransform(test_pts, test_img_pts, h1);

      float score1 = 0.0f, score2 = 0.0f;

      for( auto &p : test_img_pts )
        score1 += img_pyr[pyr_num_levels - 1].at<uchar>(p.y, p.x);

      perspectiveTransform(test_pts, test_img_pts, h2);

      for( auto &p : test_img_pts )
        score2 += img_pyr[pyr_num_levels - 1].at<uchar>(p.y, p.x);

      if( score2 > score1 )
        std::reverse(img_pts.begin(),img_pts.end());

    }
    cornerSubPix ( img_pyr[pyr_num_levels - 1], img_pts, Size ( 11,11 ),
                    Size ( -1,-1 ), TermCriteria ( TermCriteria::EPS+TermCriteria::COUNT, 30, 0.1 ) );

    for( int l = pyr_num_levels - 2; l >= 0; l-- )
    {
      for( auto &p : img_pts )
        p *= 2.0f;
      cornerSubPix ( img_pyr[l], img_pts, Size ( 11,11 ),
                    Size ( -1,-1 ), TermCriteria ( TermCriteria::EPS+TermCriteria::COUNT, 30, 0.1 ) );
    }
  }
  return corners_found;
}

CameraCalibrationBase::CameraCalibrationBase( int cache_max_size, std::string cache_folder ) :
  cache_max_size_(cache_max_size),
  cache_folder_(cache_folder)
{

  if(cache_max_size_ < 1)
    cache_max_size_ = 1;

  cache_folder_ += "/";
  cache_folder_ += cache_folder_basename;
  uuid_t uuid;
  char uuid_str[37]; 
  uuid_generate(uuid);
  uuid_unparse_lower(uuid, uuid_str);
  cache_folder_ += uuid_str;
  
  path cf_path(cache_folder_);
  if( !create_directory( cf_path ) )
    throw std::runtime_error("Failed to create the cache folder");
}

CameraCalibrationBase::~CameraCalibrationBase()
{
  clearDiskCache();
  path cf_path(cache_folder_);
  remove(cf_path);
}

void CameraCalibrationBase::clearDiskCache()
{
  path cf_path(cache_folder_);
  if (exists(cf_path) && is_directory(cf_path) )    
  {
    // cf_path actually exist: delete all the previously cached files inside
    for (directory_iterator d_iter(cf_path); d_iter!=directory_iterator(); d_iter++)
    {
      if (boost::starts_with( d_iter->path().filename().string(), cache_file_basename ))
        remove(d_iter->path());
    }
  }
}

void CameraCalibrationBase::cachePutImage( int i, cv::Mat &img )
{
  images_cache_.push_front(pair<int,Mat>(i,img));
  if( int(images_cache_.size()) > cache_max_size_ )
  {
    // Save to disk the oldest image in the cache
    imwrite( getCacheFilename(images_cache_.back().first), images_cache_.back().second );
    // .. and remove it from memory
    images_cache_.pop_back();
  }
}

Mat CameraCalibrationBase::cacheGetImage( int i )
{
  // Look for the image
  auto it = images_cache_.begin();
  for ( ; it != images_cache_.end(); it++ )
    if( it->first == i )
      break;
  
  Mat img;
  
  if( it == images_cache_.begin() )
  {
    // Cache contains the i-th image and it is the newest element: already in the right position!
    img = it->second;
  }
  else if( it != images_cache_.end() )
  {
    // Cache contains the i-th image: move it to front
    img = it->second;
    images_cache_.splice( images_cache_.begin(), images_cache_, it, std::next( it ) );
  }
  else
  {
    // Cache does not contain the i-th image: load it from file and push_to front

    img = imread(getCacheFilename(i), cv::IMREAD_COLOR);
    
    images_cache_.push_front(pair<int,Mat>(i,img));  
    // In case, remove from memory the oldest image
    if( int(images_cache_.size()) > cache_max_size_ )
    {
      string cache_fn = getCacheFilename(images_cache_.back().first);
      path cf_path( cache_fn );
      
      if ( !exists(cf_path) )
        // Not yet cached into disk
        imwrite( cache_fn, images_cache_.back().second );
      
      images_cache_.pop_back();
    }
  }
  
  return img;
}

string CameraCalibrationBase::getCacheFilename( int i )
{
  stringstream sstr;
  sstr<<cache_folder_;
  sstr<<"/";
  sstr<<cache_file_basename;
  sstr<<setfill('0')<<setw(8)<<i;
  sstr<<".png";
  
  return sstr.str();
}

CameraCalibration::CameraCalibration( int cache_max_size, std::string cache_folder ) :
  CameraCalibrationBase(cache_max_size, cache_folder )
{}

bool CameraCalibration::addImage( cv::Mat &img )
{
  // Check image size
  if( num_images_ || image_size_ != cv::Size(-1,-1) )
    if( img.size() != image_size_ )
      return false;

  Mat img_gray;
  if( img.channels() == 3 )
    cvtColor ( img, img_gray, cv::COLOR_BGR2GRAY );
  else if( img.channels() == 1 )
    img_gray = img;
  else
    // Unknown format
    return false;

  // Extract corners, otherwise return false
  vector<Point2f> img_pts;
  if( !findChessboardCornersPyr( img_gray, board_size_, img_pts, pyr_num_levels_, pattern_has_white_circle_) )
    return false;

  // Store extracted corners
  images_points_.push_back(img_pts);
  
  images_masks_.push_back(true);
  per_view_errors_.push_back( std::numeric_limits<double>::infinity() );
  
  // First image? Set image size
  if( !num_images_ )
    image_size_ = img.size();
  
  // Add the image to cache
  cachePutImage(num_images_, img );
  
  num_images_++;
  num_active_images_++;
  return true;
}

bool CameraCalibration::addImageFile ( string &filename )
{
  Mat img = imread( filename, cv::IMREAD_UNCHANGED );
  if( img.empty() )
    return false;
  
  return addImage( img );
}

void CameraCalibration::setImageActive( int i, bool active )
{ 
  if( images_masks_[i] != active )
  {
    images_masks_[i] = active;
    num_active_images_ += active?1:-1;
  }
}

// void extractImagePoints( int pyr_num_levels, int file_num_limit, bool show_corners, int resize_vis )
// {
//   if( image_filenames_.empty() || board_size_.width < 2 || board_size_.height < 2)
//     return;
// 
//   images_points_.clear();
//   images_points_.reserve(image_filenames_.size());
// 
//   int tot_file_list_num = image_filenames_.size();
//   int ctr = 0;
//   for( int iter=0; iter<tot_file_list_num; iter++ )
//   {
//     string filename = image_filenames_[iter];
//     //std::cout << "Examining img file (" << iter+1 << "," << tot_file_list_num << "): " << filename << std::endl;
//     std::cout << "Img file (" << iter+1 << "," << tot_file_list_num << ") (y/n): ";
//     Mat img = imread(filename, cv::IMREAD_COLOR);
//     if( !img.empty() )
//     {
//       image_size_ = img.size();
//       Mat img_gray;
//       cvtColor ( img, img_gray, cv::COLOR_BGR2GRAY );
// 
//       vector<Point2f> img_pts;
//       if( findChessboardCornersPyr( img_gray, board_size_, img_pts, pyr_num_levels) )
//       {
//         //images_points_.push_back ( img_pts );
//         drawChessboardCorners ( img, board_size_, Mat ( img_pts ), true );
//         if( show_corners )
//         {
//           //showImage(img, "Corners", true, 10);
//           Mat tmp_img = img.clone();
//           if(resize_vis > 0)
//             cv::resize(tmp_img, tmp_img, cv::Size(), 1.0f/((float)resize_vis), 1.0f/((float)resize_vis));
//           imshow("Corners", tmp_img);
//           int key = waitKey(0);
//           //cout << "Pressed key: " << key << endl;
//           if(key == 121)
//           {
//             ctr++;
//             std::cout << "y" << std::endl;
//             images_points_.push_back(img_pts);
//             if(ctr >= file_num_limit && file_num_limit > 0)
//               break;
//           }
//           else
//           {
//             std::cout << "n" << std::endl;
//           }
//         }
//       }
//       else
//       {
//         std::cout << "n" << std::endl;
//       }
//     }
//   }
// }

double CameraCalibration::calibrate()
{
  // Use only the selected images
  std::vector< std::vector<cv::Point2f> > calib_images_points;
  for( int i = 0; i < num_images_; i++ )
  {
    if( images_masks_[i] )
      calib_images_points.push_back(images_points_[i]);
  }
  
  if( !calib_images_points.size() )
    return std::numeric_limits<double>::infinity();
  
  vector<vector<Point3f> > object_points(1);
  calcBoardCornerPositions ( object_points[0], board_size_, square_size_ );
  object_points.resize ( calib_images_points.size(), object_points[0] );

  int flag = 0;
  if ( fix_principal_point_ ) flag |= cv::CALIB_FIX_PRINCIPAL_POINT;
  if ( zero_tan_dist_ ) flag |= cv::CALIB_ZERO_TANGENT_DIST;
  if ( fix_aspect_ratio_ ) flag |= cv::CALIB_FIX_ASPECT_RATIO;

  vector<Mat> r_vecs, t_vecs;
  camera_matrix_ = Mat::eye ( 3, 3, CV_64F );
  dist_coeffs_ = Mat::zeros ( 8, 1, CV_64F );
  
  cv::calibrateCamera ( object_points, calib_images_points, image_size_, camera_matrix_,
                        dist_coeffs_, r_vecs, t_vecs,
                        flag|cv::CALIB_FIX_K4|cv::CALIB_FIX_K5|cv::CALIB_FIX_K6 );

  // Compute reprojection error
  vector<Point2f> rep_image_points;
  int num_points = 0, i_calib = 0;
  double total_err = 0, err;
  int obj_pts_size = ( int ) object_points[0].size();

  for ( int i = 0; i < num_images_; i++ )
  {
    if( images_masks_[i] )
    {
      projectPoints ( Mat ( object_points[0] ), r_vecs[i_calib], t_vecs[i_calib], camera_matrix_,
                    dist_coeffs_, rep_image_points );
      err = norm ( Mat ( calib_images_points[i_calib++] ), Mat ( rep_image_points ), NORM_L2 );

      per_view_errors_[i] = std::sqrt ( err*err/obj_pts_size );
    
      total_err += err*err;
      num_points += obj_pts_size;
    }
    else
      per_view_errors_[i] = std::numeric_limits<double>::infinity();
  }

  return std::sqrt ( total_err/num_points );
}

PinholeCameraModel CameraCalibration::getCamModel()
{
  return PinholeCameraModel( camera_matrix_, image_size_.width,
                             image_size_.height, dist_coeffs_ );
}

void CameraCalibration::setCamModel( cv_ext::PinholeCameraModel &model )
{
  camera_matrix_ = model.cameraMatrix();
  dist_coeffs_ = model.distorsionCoeff();
  image_size_ = model.imgSize();
}

void CameraCalibration::computeExtrinsicParameters( cv::Mat &r_vec, cv::Mat &t_vec )
{
  vector<Point3f> object_points, corner_pos;
  vector<Point2f> image_points;

  calcBoardCornerPositions ( corner_pos, board_size_, square_size_ );
  object_points.reserve(corner_pos.size()*num_images_);
  image_points.reserve(corner_pos.size()*num_images_);
  for( int i = 0; i < num_images_; i++ )
  {
    if( images_masks_[i] )
    {
      object_points.insert(object_points.end(), corner_pos.begin(), corner_pos.end());
      image_points.insert(image_points.end(), images_points_[i].begin(), images_points_[i].end());
    }
  }

  solvePnP(object_points, image_points, camera_matrix_, dist_coeffs_, r_vec, t_vec );
}

void CameraCalibration::getCornersImage( int i, cv::Mat &corners_img, float scale_factor )
{
  Mat img = cacheGetImage( i );
  
  if( img.channels() == 3 )
    corners_img = img.clone();
  else
    cvtColor ( img, corners_img, COLOR_GRAY2BGR );
  
  if( scale_factor > 1 )
  {
    float scale = 1.0f/scale_factor;
    std::vector<cv::Point2f> img_pts;
    for( auto &p : images_points_[i] )
      img_pts.push_back(scale*p);
    cv::resize(corners_img, corners_img, cv::Size(), scale, scale);
    drawChessboardCorners ( corners_img, board_size_, Mat ( img_pts ), true );
  }
  else
    drawChessboardCorners ( corners_img, board_size_, Mat ( images_points_[i] ), true );
}

void CameraCalibration::getUndistortedImage( int i, cv::Mat &und_img, float scale_factor )
{
  if( camera_matrix_.empty() || dist_coeffs_.empty() )
    return;
  
  Mat img = cacheGetImage( i );
  und_img = Mat(img.size(), img.type() );
  cv::undistort ( img, und_img, camera_matrix_, dist_coeffs_ );
  
  if( scale_factor > 1 )
  {
    float scale = 1.0f/scale_factor;
    cv::resize(und_img, und_img, cv::Size(), scale, scale);
  }
}

void CameraCalibration::getCornersDistribution( float kernel_stdev, cv::Mat &corner_dist, float scale_factor )
{
  if( scale_factor < 1 ) scale_factor = 1.0f;
  
  float scale = 1.0f/scale_factor;
  Mat accumulator = Mat::zeros(Size(scale*image_size_.width, scale*image_size_.height), 
                               cv::DataType<float>::type);
  
  for( int i = 0; i < int(images_points_.size()); i++ )
  {
    if(images_masks_[i])
    {
      for( auto &p : images_points_[i] )
        accumulator.at<float>(scale*p.y, scale*p.x) += 1.0f;
    }
  }

  int kernel_size = cvRound(scale*kernel_stdev*4*2 + 1)|1;
  Mat kernel1D = getGaussianKernel( kernel_size, kernel_stdev, CV_32F );
  normalize(kernel1D,kernel1D, 0.0, 1.0, cv::NORM_MINMAX, cv::DataType<float>::type);
  sepFilter2D(accumulator, corner_dist, -1, kernel1D, kernel1D );
}

StereoCameraCalibration::StereoCameraCalibration( int cache_max_size, std::string cache_folder ) :
  CameraCalibrationBase(cache_max_size, cache_folder )
{}

void StereoCameraCalibration::setCamModels(vector< PinholeCameraModel >& models)
{

}

vector< PinholeCameraModel > StereoCameraCalibration::getCamModels()
{

}

bool StereoCameraCalibration::addImagePair(vector< Mat >& imgs)
{

}

bool StereoCameraCalibration::addImagePairFiles(vector< string >& filenames)
{

}

void StereoCameraCalibration::setImagePairActive(int i, bool active)
{

}

double StereoCameraCalibration::calibrate()
{

}

void cv_ext::readExtrinsicsFromFile( std::string filename, cv::Mat &r_vec, cv::Mat &t_vec )
{
  int pos1 = filename.length() - 4, pos2 = filename.length() - 5;
  std::string ext_str1 = filename.substr ((pos1 > 0)?pos1:0);
  std::string ext_str2 = filename.substr ((pos2 > 0)?pos2:0);

  if( ext_str1.compare(".yml") && ext_str2.compare(".yaml") )
    filename += ".yml";

  FileStorage fs(filename, FileStorage::READ);

  fs["r_vec"] >> r_vec;
  fs["t_vec"] >> t_vec;

  fs.release();
}

void cv_ext::writeExtrinsicsToFile( std::string filename, const cv::Mat &r_vec, 
                                    const cv::Mat &t_vec )
{
  int pos1 = filename.length() - 4, pos2 = filename.length() - 5;
  std::string ext_str1 = filename.substr ((pos1 > 0)?pos1:0);
  std::string ext_str2 = filename.substr ((pos2 > 0)?pos2:0);

  if( ext_str1.compare(".yml") && ext_str2.compare(".yaml") )
    filename += ".yml";

  FileStorage fs(filename, FileStorage::WRITE);

  fs << "r_vec" << r_vec;
  fs << "t_vec" << t_vec;

  fs.release();
}