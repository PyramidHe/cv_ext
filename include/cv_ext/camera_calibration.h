#pragma once

#include <string>
#include <vector>
#include <utility>
#include <list>

#include <opencv2/opencv.hpp>
#include "cv_ext/pinhole_camera_model.h"

namespace cv_ext
{

/** @brief Abstract base class for calibration objects */
class CameraCalibrationBase
{
public:

  /** @brief Object constructor
   * 
   * @param[in] cache_max_size Max number of calibration images kept in memory before start to cache them to disk
   * @param[in] cache_folder Path of the directory used to cache the calibration images
   * 
   * The constructor creates the directory cache_folder used to temporarily cache the calibration images. 
   * If this directory exits, the constructor deletes all the images previously saved
   */
  CameraCalibrationBase( int cache_max_size, std::string cache_folder );
  
  /** @brief Object destructor
   * 
   * The destructor deletes all the images temporarily cached (see the constructor)
   */
  virtual ~CameraCalibrationBase();
  
  /** @brief Set the size of the board, i.e. the number of internal corners by width and height */
  void setBoardSize( cv::Size s ){ board_size_ = s; };
  
  /** @brief Provide the size of the board, i.e. the number of internal corners by width and height */
  cv::Size boardSize(){ return board_size_; };
  
  /** @brief Set the size of a chesserboard square in the defined unit (points, millimeters, etc) */
  void setSquareSize( float s ){ square_size_ = s; };
  
  /** @brief Provide the size of a chesserboard square in the defined unit (points, millimeters, etc) */
  float squareSize(){ return square_size_; };
  
  /** @brief If the chesserboard has a white circle in the black square corresponding to the origin 
   *         of the reference frame, call this function with the enable parameter as true
   * 
   * Set to false by default
   * 
   * @note The use of a chesserboard with a white circle in the black square corresponding to the origin 
   *       of the reference frame is generally recommended
   */
  void setUseChessboardWhiteCircle( bool enable ){ pattern_has_white_circle_ = enable; };
  
  /** @brief Return true if the chesserboard has a white circle in the black square corresponding to the origin 
   *         of the reference frame
   */
  bool useChessboardWhiteCircle(){ return pattern_has_white_circle_; };
  
  /** @brief If enabled, the calibratin uses a provided camera model as initial guess
   * 
   * Set to false by default
   */
  void setUseIntrinsicGuess( bool enable ){ use_intrinsic_guess_ = enable; };
  
  /** @brief Return true if the calibratin uses a provided camera model as initial guess 
   */
  bool useIntrinsicGuess(){ return use_intrinsic_guess_; };
  
  /** @brief If enabled, consider in the calibratin only fy as a free parameter, with fx/fy = 1
   * 
   * Set to false by default
   */
  void setFixAspectRatio( bool enable ){ fix_aspect_ratio_ = enable; };
  
  /** @brief Return true if the calibration considers only fy as a free parameter, with fx/fy = 1
   */
  bool fixAspectRatio(){ return fix_aspect_ratio_; };
  
  /** @brief If enabled, the principal point is not changed during the global optimization
   * 
   * Set to false by default
   */
  void setFixPrincipalPoint( bool enable ){ fix_principal_point_ = enable; };
  
  /** @brief Return true if the principal point is not changed during the global optimization
   */
  void fixPrincipalPoint( bool enable ){ fix_principal_point_ = enable; };
  
  /** @brief If enabled, the calibratin assumes zero tangential distortion
   * 
   * Set to false by default
   */
  void setZeroTanDist( bool enable ){ zero_tan_dist_ = enable; };
    
  /** @brief Return true if the calibratin assumes zero tangential distortion  */
  bool zeroTanDist(){ return zero_tan_dist_; };
  
  /** @brief Set the number of levels of the gaussian image pyramid used to extract corners
   * 
   * @param[in] pyr_num_levels Numbers of pyramid levels, it should be greater or equal than 1.
   * 
   * Build a gaussian pyramid of the image and start to extract the corners from the higher
   * level of a gaussian pyramid. For large images, it may be useful to use a 2 or 3 levels pyramid.
   * Set to 1 by default
   */
  void setPyramidNumLevels( int pyr_num_levels ) { pyr_num_levels_ = pyr_num_levels; };

  /** @brief Provide the number of levels of the gaussian image pyramid used to extract corners, 
   *         see setPyramidNumLevels() */
  int pyramidNumLevels() { return pyr_num_levels_; };

 /** @brief Provide the size of images used for calibration
  * 
  * A (-1,-1) size is returnend if no images have been added
  */  
  cv::Size imagesSize(){ return image_size_; }
  
  /** @brief Pure virtual method that should be overridden in derived classes
   * 
   * @return Some metric about the calibration
   */
  virtual double calibrate() = 0;
  
protected:
  
  void clearDiskCache();
  void cachePutImage( int i, cv::Mat &img );
  cv::Mat cacheGetImage( int i );
  std::string getCacheFilename( int i );
  
  int cache_max_size_;
  std::string cache_folder_;
  cv::Size board_size_ = cv::Size(-1,-1);
  float square_size_ = 0.0f;
  bool pattern_has_white_circle_ = false,
       use_intrinsic_guess_ = false,
       fix_aspect_ratio_ = false, 
       zero_tan_dist_ = false,
       fix_principal_point_ = false;
  int pyr_num_levels_ = 1;
  
  cv::Size image_size_ = cv::Size(-1,-1);

private:
  /** List used to implement a very simple, linear-time access cache */
  std::list< std::pair<int, cv::Mat> > images_cache_;
};


/** @brief CameraCalibration is a class to be used to estimate the intrisic parameters of a single camera */
class CameraCalibration : public CameraCalibrationBase
{
public:

  /** @brief Object constructor
   * 
   * @param[in] cache_max_size Max number of calibration images kept in memory before start to cache them to disk
   * @param[in] cache_folder Path of the directory used to cache the calibration images
   * 
   * The constructor creates the directory cache_folder used to temporarily cache the calibration images. 
   * If this directory exits, the constructor deletes all the images previously saved
   */
  CameraCalibration( int cache_max_size = 100, std::string cache_folder = "/tmp" );
  
  /** @brief Object destructor
   * 
   * The destructor deletes all the images temporarily cached (see the constructor)
   */
  virtual ~CameraCalibration(){};
  
  /** @brief Set a previously computed camera model
   * 
   * If setUseIntrinsicGuess() is set to true, this model will be used as an initial guess in the calibration
   */
  void setCamModel( const PinholeCameraModel &model );
  
  /** @brief Provide the resulting camera model 
   * 
   * @note If no calibration has been performed, or no models have been set with setCamModel(),
   *       this method provides a default PinholeCameraModel object
   */
  void getCamModel( PinholeCameraModel &cam_model );
  
  /** Add an image to be used for calibration
   * 
   * @param[in] img A reference to to a one or three channels image
   * 
   * @return True if the image the chessboard has been succesfully extracted, false otherwise
   */
  bool addImage( cv::Mat &img );

  /** @brief Load and add an image to be used for calibration
   * 
   * @param[in] filename Name of image file to be loaded.
   * 
   * @return True if the image is valid and the chessboard has been succesfully extracted, false otherwise
   */  
  bool addImageFile ( std::string &filename );
  
  /** @brief Provide the number of images succesfully added with the addImage() or addImageFile()
   *         functions so far */
  int numImages(){ return num_images_; };

  /** @brief Provide the number of active images, i.e. the images actually used for 
   *         calibration (see setImageActive() and calibrate()) */
  int numActiveImages(){ return num_active_images_; };
  
  /** @brief Set whether an added image will be used in the calibration process
   * 
   * @param[in] i Index of the image, from 0 to numImages() - 1
   * @param[in] active If false, the image with index i will not be used for calibration
   * 
   * By default, all added images are iused for calibration.
   */
  void setImageActive( int i, bool active );
  
  /** Return true if an added image will be used in the calibration process
   * 
   * @param[in] i Index of the image, from 0 to numImages() - 1
   */
  bool isImageActive( int i ){ return images_masks_[i]; };
  
  /** @brief Perform the calibration.
   * 
   * @return The root mean squared reprojection error, computed only on the images marked as active
   * 
   * The calibration is performed using only the images marked as active (see setImageActive())
   * If no images have been added (see addImage() and addImageFile()), or all images have been marked 
   * as not active, this function will return an infinite value
   */
  virtual double calibrate();

  /** @brief Provide a root mean squared reprojection error for the i-th image 
   * 
   * @param[in] i Index of the image, from 0 to numImages() - 1
   * 
   * If the last calibration has not been performed using the required image, 
   * this method will return an infinite value
   */
  double getReprojectionError( int i ){ return per_view_errors_[i]; };
  
  /** @brief Provide a possibly scaled image with drawn the detected chessboard corners
   * 
   * @param[in] i Index of the image, from 0 to numImages() - 1
   * @param[out] corners_img Output image with represented the extracted corners
   * @param[in] scale_factor The output image scale factor, it should be >= 1 
   */  
  void getCornersImage( int i, cv::Mat &corners_img, float scale_factor = 1.0f );

  /** @brief Provide a possibly scaled image that depicts a qualitative representation of the 
   *  non-normalized density of the chesserboard corners
   * 
   * @param[in] kernel_stdev Standard deviation of the Gaussian kernel used in the density 
   *                         estimation
   * @param[out] corner_dist Output corner distribution image
   * @param[in] scale_factor The output image scale factor, it should be >= 1
   * 
   * getCornersDistribution() considers the corners extracted from each added image (see addImage() and 
   * addImageFile()) marked as active (see setImageActive()).
   * The density is obtained by means of kernel density estimation, i.e. a simplified version 
   * of the Parzen–Rosenblatt window method, using a non-normalized Gaussian kernel (kernel(0,0) = 1) 
   * with standard deviation kernel_stdev.
   */  
  void getCornersDistribution( float kernel_stdev, cv::Mat &corner_dist, float scale_factor = 1.0f );
  
  /** Provide a possibly scaled image, undistorted using the current calibration parameters
   * 
   * @param[in] i Index of the image, from 0 to numImages() - 1
   * @param[out] und_img Output undistorted image
   * @param[in] scale_factor The output image scale factor, it should be >= 1
   */
  void getUndistortedImage( int i, cv::Mat &und_img, float scale_factor = 1.0f );
  
  // TODO Move this function away??
  void computeExtrinsicParameters( cv::Mat &r_vec, cv::Mat &t_vec );

  // TODO void clear();
  
private:
  
  int num_images_ = 0, num_active_images_ = 0;
  cv::Mat camera_matrix_, dist_coeffs_;
  
  std::vector< std::vector<cv::Point2f> > images_points_;
  std::vector<bool> images_masks_;
  std::vector<double> per_view_errors_;
};

class StereoCameraCalibration : public CameraCalibrationBase
{ 
  /** @brief Object constructor
   * 
   * @param[in] cache_max_size Max number of calibration images kept in memory before start to cache them to disk
   * @param[in] cache_folder Path of the directory used to cache the calibration images
   * 
   * The constructor creates the directory cache_folder used to temporarily cache the calibration images. 
   * If this directory exits, the constructor deletes all the images previously saved
   */
  StereoCameraCalibration( int cache_max_size = 100, std::string cache_folder = "/tmp" );
  
  /** @brief Object destructor
   * 
   * The destructor deletes all the images temporarily cached (see the constructor)
   */
  virtual ~StereoCameraCalibration(){};
  
  /** @brief If enabled, enforce the focal lenghts to be the same for both camera
   *
   * This method has effect if no camera model has been provided in input (see setCamModels()) or
   * setUseIntrinsicGuess() is set to true.
   * Set to false by default
   */
  void setForceSameFocalLenght( bool enable ){ force_same_focal_lenght_ = enable; }; 

  /** @brief Return true if the calibration enforces the focal lenghts to be the same for both camera, 
   *         see setForceSameFocalLenght() */
  bool forceSameFocalLenght(){ return force_same_focal_lenght_; }; 
  
  
  void setCamModels( const std::vector< PinholeCameraModel > &models );   
 
  /** @brief Provide the resulting camera models
   * 
   * @note If no calibration has been performed, or no models have been set with setCamModels(),
   *       this method provides two default PinholeCameraModel objects.
   */
  void getCamModels( std::vector< PinholeCameraModel > &cam_models );

  /** @brief Set the extrinsic parameters that define the stereo pair // TODO to be removed from here
   * 
   * @param[in] r_mat Rotation matrix between the first and the second camera
   * @param[in] t_vec Translation vector between the two cameras
   */
  void setExtrinsicsParameters( const cv::Mat &r_mat, const cv::Mat &t_vec );
  
  /** @brief Provide the resulting extrinsic parameters
   * 
   * @param[out] r_mat Rotation matrix between the first and the second camera
   * @param[out] t_vec Translation vector between the two cameras
   * 
   * @note If no calibration has been performed, this method provides two empty matrices
   */
  void getExtrinsicsParameters( cv::Mat &r_mat, cv::Mat &t_vec );

  /** @brief Provide the resulting disparity-to-depth mapping matrix
   * 
   * @param[out] map A 4x4 disparity-to-depth mapping matrix
   * 
   * @note You should call setupRectification() before, with valid stereo calibration parameters, 
   *       otherwise this method provides an empty matrix
   */
  void getDisp2DepthMap( cv::Mat &map ){ map = disp2depth_mat_; };
  
  /** @brief Provide a pair of region of interest representing the areas of the rectified image where 
   *         all pixels are valid // TODO to be removed from here
   * 
   * @param[out] roi Output rect pair
   * 
   * @note You should call setupRectification() before, with valid stereo calibration parameters, 
   *       otherwise this method provides two undefined rectangles
   */
  void getRegionsOfInterest( std::vector < cv::Rect > &roi );
  
  bool addImagePair( std::vector< cv::Mat > &imgs );
  bool addImagePairFiles ( std::vector< std::string > &filenames );
  
  int numImagePairs(){ return num_pairs_; };

  int numActiveImagePairs(){ return num_active_pairs_; };
  
  void setImagePairActive( int i, bool active );
  
  bool isImagePairActive( int i ){ return pairs_masks_[i]; };
  
  /** @brief Perform the calibration.
   * 
   * @return The average epipolar error, computed only on the image pairs marked as active
   * 
   * The calibration is performed using only the image pairs marked as active (see setImagePairActive())
   * If no image pairs have been added (see addImagePair() and addImagePairFiles()), or all images have been marked 
   * as not active, this function will return an infinite value
   */  
  virtual double calibrate();

  /** @brief Provide average epipolar error for the i-th image pair
   * 
   * @param[in] i Index of the image pair, from 0 to numImagePairs() - 1
   * 
   * If the last calibration has not been performed using the required image pair, 
   * this method will return an infinite value
   */
  double getEpipolarError( int i ){ return per_view_errors_[i]; };

  /** @brief Provide a pair possibly scaled images with drawn the detected chessboard corners
   * 
   * @param[in] i Index of the image pair, from 0 to numImagePairs() - 1
   * @param[out] corners_img Output image pair with represented the extracted corners
   * @param[in] scale_factor The output image scale factor, it should be >= 1 
   */  
  void getCornersImagePair( int i, cv::Mat corners_imgs[2], float scale_factor = 1.0f );
  
  /** @brief Provide a pair possibly scaled images that depicts a qualitative representation of the 
   *  non-normalized density of the chesserboard corners
   * 
   * @param[in] kernel_stdev Standard deviation of the Gaussian kernel used in the density 
   *                         estimation
   * @param[out] corner_dist Output corner distribution image
   * @param[in] scale_factor The output image scale factor, it should be >= 1
   * 
   * getCornersDistribution() considers the corners extracted from each added image pair
   * (see addImagePair() and addImagePairFiles()) marked as active (see setImagePairActive()).
   * The density is obtained by means of kernel density estimation, i.e. a simplified version 
   * of the Parzen–Rosenblatt window method, using a non-normalized Gaussian kernel (kernel(0,0) = 1) 
   * with standard deviation kernel_stdev
   */  
  void getCornersDistribution( float kernel_stdev, cv::Mat corner_dists[2], float scale_factor = 1.0f );
  
  
  void setupRectification();
  
  void rectifyImage( const std::vector< cv::Mat > &imgs, std::vector< cv::Mat > &rect_imgs );
  
private:
  
  int num_pairs_ = 0, num_active_pairs_ = 0;
  bool force_same_focal_lenght_ = false;
  cv::Mat camera_matrices_[2], dist_coeffs_[2];
  cv::Mat r_mat_, t_vec_;
  cv::Mat rect_map_[2][2], disp2depth_mat_;
  cv::Rect rect_roi_[2];
  
  std::vector< std::vector<cv::Point2f> > images_points_[2];
  std::vector<bool> pairs_masks_;
  std::vector<double> per_view_errors_;
}; 

void readExtrinsicsFromFile( std::string filename, cv::Mat &r_vec, cv::Mat &t_vec );
void writeExtrinsicsToFile( std::string filename, const cv::Mat &r_vec, const cv::Mat &t_vec );

}
