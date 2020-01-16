#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

#include "cv_ext/types.h"
#include "cv_ext/aligned_mat.h"

namespace cv_ext
{
/**
 * @brief ImagePyramid is an utility class used to produce a gaussian or a general image pyramid 
 *        from an input image
 */
class ImagePyramid
{
public:

  /**
   * @brief Default constructor: it creates an empty pyramid
   */  
  ImagePyramid() = default;

  ImagePyramid ( const ImagePyramid& other ) = delete;
  ImagePyramid ( ImagePyramid&& other ) = default;
  ImagePyramid& operator= ( const ImagePyramid& other ) = delete;

  /**
   * @brief Constructor that builds a gaussian image pyramid from an input image
   *
   * @param[in] img Input image used to build the pyramid
   * @param[in] pyr_num_levels Numbers of pyramid levels, it should be greater or equal than 1.
   * @param[in] data_type Desired pyramid elements type as provided by the OpenCV template "trait" class
   *                      cv::DataType< T >::type, where T a basic type (char, float, ,...).
   *                      If data_type is negative, the pyramid's images will have the same type as the input image
   * @param[in] deep_copy If true, make a deep copy of the input image as level 0 of the pyramid
   * @param[in] align If not MEM_ALIGN_NONE, the data will be aligned at the requested boundary
   *
   * A gaussian pyramid is built smoothing with a gaussian filter the input image and then subsampling
   * by a scale factor of 2 the smoothed image
   *
   * @note The number of channels of each pyramid's images is the the same as the input image img
   */
  ImagePyramid( const cv::Mat &img, int pyr_num_levels, int data_type = -1, bool deep_copy = true,
                MemoryAlignment align = MEM_ALIGN_NONE );

  /**
   * @brief Builds a gaussian image pyramid from an input image
   *
   * @param[in] img Input image used to build the pyramid
   * @param[in] pyr_num_levels Numbers of pyramid levels, it should be greater or equal than 1.
   * @param[in] data_type Desired pyramid elements type as provided by the OpenCV template "trait" class
   *                      cv::DataType< T >::type, where T a basic type (char, float, ,...).
   *                      If data_type is negative, the pyramid's images will have the same type as the input image
   * @param[in] deep_copy If true, make a deep copy of the input image as level 0 of the pyramid
   * @param[in] align If not MEM_ALIGN_NONE, the data will be aligned at the requested boundary
   * 
   * A gaussian pyramid is built smoothing with a gaussian filter the input image and then subsampling
   * by a scale factor of 2 the smoothed image
   *
   * @note The number of channels of each pyramid's images is the the same as the input image img
   */  
  void create( const cv::Mat &img, int pyr_num_levels, int data_type = -1, bool deep_copy = true,
               MemoryAlignment align = MEM_ALIGN_NONE );

  /**
   * @brief Builds a general image pyramid with user defined scale factor from an input image
   *
   * @param[in] img Input image used to build the pyramid
   * @param[in] pyr_num_levels Numbers of pyramid levels, it should be greater or equal than 1.
   * @param[in] pyr_scale_factor Desired scale factor between two consecutive levels
   * @param[in] data_type Desired pyramid elements type as provided by the OpenCV template "trait" class
   *                      cv::DataType< T >::type, where T a basic type (char, float, ,...).
   *                      If data_type is negative, the pyramid's images will have the same type as the input image
   * @param[in] interp_type Interpolation type used to resize the image between two consecutive levels
   * @param[in] deep_copy If true, make a deep copy of the input image as level 0 of the pyramid
   * @param[in] align If not MEM_ALIGN_NONE, the data will be aligned at the requested boundary
   *
   * A general image pyramid is built resizing the input image with the given scale factor and the given
   * interpolation type
   *
   * @note The number of channels of each pyramid's images is the the same as the input image img
   */   
  void createCustom( const cv::Mat &img, int pyr_num_levels, double pyr_scale_factor, int data_type = -1,
                     InterpolationType interp_type = cv_ext::INTERP_NEAREST_NEIGHBOR, bool deep_copy = true,
                     MemoryAlignment align = MEM_ALIGN_NONE );
  
  /**
   * @brief Provides the numbers of pyramid levels
   */  
  int numLevels()  const { return num_levels_; };
  
  /**
   * @brief Provides the scale factor between two consecutive pyramid levels
   */  
  double scaleFactor() const { return scale_factor_; };

  /**
   * @brief Provides a reference of the image associated to a desired pyramid's level
   * 
   * @param[in] pyr_level Desired pyramid's level
   */  
  cv::Mat& operator[]( int pyr_level ){  return pyr_imgs_[pyr_level]; };
  
  /**
   * @brief Provides a reference of the image associated to a desired pyramid's level
   * 
   * @param[in] pyr_level Desired pyramid's level
   */  
  cv::Mat& at( int pyr_level ){  return pyr_imgs_[pyr_level]; };

  /**
   * @brief Provides a reference of the image associated to a desired pyramid's level
   *
   * @param[in] pyr_level Desired pyramid's level
   */
  const cv::Mat& operator[]( int pyr_level ) const {  return pyr_imgs_[pyr_level]; };

  /**
   * @brief Provides a reference of the image associated to a desired pyramid's level
   *
   * @param[in] pyr_level Desired pyramid's level
   */
  const cv::Mat& at( int pyr_level ) const {  return pyr_imgs_[pyr_level]; };

  /**
   * @brief Provides the scale associated to a desired pyramid's level
   * 
   * @param[in] pyr_level Desired pyramid's level
   */    
  double getScale( int pyr_level ) const;
  
private:
  
  void buildPyr( const cv::Mat& img, int data_type, bool deep_copy, MemoryAlignment align );

  int num_levels_ = 0;
  double scale_factor_ = 0.0;

  std::vector<cv_ext::AlignedMat> pyr_imgs_;
  std::vector<double> scales_; 
  bool gaussian_pyr_ = true;
  InterpolationType interp_type_ = cv_ext::INTERP_NEAREST_NEIGHBOR;
};

}
