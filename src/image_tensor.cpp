#include "cv_ext/image_tensor.h"
#include "cv_ext/memory.h"

using namespace cv;
using namespace cv_ext;

ImageTensor::ImageTensor ( int rows, int cols,  int depth, int data_type, MemoryAlignment align )
{
  create ( rows, cols, depth, data_type, align );
}

ImageTensor::~ImageTensor() 
{
  releaseBuf();
}

void ImageTensor::releaseBuf()
{
  if( data_buf_ )
    CV_EXT_ALIGNED_FREE( data_buf_ );
  data_buf_ = nullptr;
}

void ImageTensor::create ( int rows, int cols, int depth, int data_type, MemoryAlignment align )
{
  rows_ = rows;
  cols_ = cols;
  
  releaseBuf();
  data_.clear();
  data_.reserve( depth );

  if( align == MEM_ALIGN_NONE )
  {
    for( int i = 0; i < depth; i++ )
      data_.push_back( Mat(Size(cols_,rows_), data_type ) );
  }
  else
  {
    // Element size in byte
    int elem_size = int(CV_ELEM_SIZE((data_type & CV_MAT_TYPE_MASK)));
    // Size of "vectorized" element (under a SIMD point of view)
    int vec_size = align/elem_size;
    // Data step for each (aligned) row
    int tensor_data_step = cols_ + ((cols_%vec_size) ? (vec_size - (cols_%vec_size)) : 0);
    // Data size for each 2D matrix of the sensor
    int data_chunk_size = rows_ * tensor_data_step * elem_size;
    // Allocate just one memory portion for the whole vector of tensors
    data_buf_ = CV_EXT_ALIGNED_MALLOC (data_chunk_size*depth, (size_t)align );
    char *tensor_data_chunk = (char *)data_buf_;
    
    for( int i = 0; i < depth; i++ )
    {
      data_.push_back( Mat( rows_ , cols_, data_type, tensor_data_chunk, tensor_data_step * elem_size ) ); 
      tensor_data_chunk += data_chunk_size;
    }
  }
}
