#pragma once

#include <cv_ext/memory.h>

namespace cv_ext
{
/**
 * @brief Utility class used to allocate a cv::Mat with specific memory aligned (16, 32, 64, .. bytes)
 *
 * @tparam _align The data will be aligned at the requested boundary, see cv_ext::MemoryAlignment
 */ 
template < MemoryAlignment _align > class BasicAlignedMat : public cv::Mat
{
public:
    
  /**
   * @brief Empty constructor: the mat should be created using the method create()
   */  
  BasicAlignedMat();

  /**
   * @brief Constructor: create a preallocated matrix with the size provided in input
   * 
   * @param [in] rows New matrix number of rows
   * @param [in] cols New matrix number of columns
   * @param [in] data_type New matrix type, use cv::DataType< T >::type 
   */
  BasicAlignedMat( int rows, int cols, int data_type );

  /**
   * @brief Constructor: create a preallocated matrix with the size provided in input
   * 
   * @param [in] size New matrix size: cv::Size(cols, rows)
   * @param [in] data_type New matrix type, use cv::DataType< T >::type 
   */
  BasicAlignedMat( cv::Size size, int data_type );

  /**
   * @brief Constructor: create a preallocated matrix with the size provided in input
   * 
   * @param [in] rows New matrix number of rows
   * @param [in] cols New matrix number of columns
   * @param [in] data_type New matrix type, use cv::DataType< T >::type 
   * @param [in] s A value used to initialize each matrix element 
   */
  BasicAlignedMat( int rows, int cols, int data_type, const cv::Scalar& s );

  /**
   * @brief Constructor: create a preallocated matrix with the size provided in input
   * 
   * @param [in] size New matrix size: cv::Size(cols, rows)
   * @param [in] data_type New matrix type, use cv::DataType< T >::type
   * @param [in] s A value used to initialize each matrix element 
   */
  BasicAlignedMat( cv::Size size, int data_type, const cv::Scalar& s );
  
  /**
   * @brief Destructor: in case, release the manually allocated aigned memory
   */
  virtual ~BasicAlignedMat(){};


  /**
   * @brief Copy constructor with a cv::Mat as l-value
   *
   * @param [in] other Source cv::Mat
   *
   * No data is copied by this constructor: the data is shared between the current and the source cv::Mat.
   *
   * @warning If the source cv::Mat has not proper memory alignment, the constructor raises an exception.
   */
  BasicAlignedMat( const cv::Mat& other, bool copy_data=false );

  /**
   * @brief Assignment operator with a cv::Mat as l-value
   *
   * @param [in] other Assigned cv::Mat
   * @param [in] copy_data This flag specifies whether the image data should be copied (true) or shared (false)
   *
   * If copy_data is false, no data is copied by this operator: in this case the data is shared between the current
   * and the input cv::Mat.
   *
   * @warning If the input cv::Mat has not proper memory alignment, this method raises an exception.
   */
  BasicAlignedMat& operator=( const cv::Mat& other );

private:

  void setAllocator();

  cv_ext::MemoryAlignment align_;
};

typedef BasicAlignedMat<CV_EXT_DEFAULT_ALIGNMENT> AlignedMat;

}
