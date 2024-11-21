#include "cv_ext/image_tensor.h"
#include "cv_ext/memory.h"

using namespace cv;
using namespace cv_ext;

template class cv_ext::ImageTensorBase<MEM_ALIGN_NONE>;
template class cv_ext::ImageTensorBase<MEM_ALIGN_16>;
template class cv_ext::ImageTensorBase<MEM_ALIGN_32>;
template class cv_ext::ImageTensorBase<MEM_ALIGN_64>;
template class cv_ext::ImageTensorBase<MEM_ALIGN_128>;
template class cv_ext::ImageTensorBase<MEM_ALIGN_256>;
template class cv_ext::ImageTensorBase<MEM_ALIGN_512>;

template < MemoryAlignment _align >
ImageTensorBase<_align >::ImageTensorBase (int rows, int cols, int depth, int data_type )
{
  create ( rows, cols, depth, data_type );
}

template < MemoryAlignment _align >
ImageTensorBase<_align >::ImageTensorBase(const ImageTensorBase<_align> &other)
    : rows_(other.rows_), cols_(other.cols_), tensor_data_step_(other.tensor_data_step_)
{
  if (other.data_buf_)
    dataDeepCopy(other);
}

template < MemoryAlignment _align >
ImageTensorBase<_align >::ImageTensorBase(ImageTensorBase<_align> &&other)
    : rows_(other.rows_), cols_(other.cols_), data_(std::move(other.data_)),
      data_buf_(other.data_buf_), tensor_data_step_(other.tensor_data_step_)
{
  other.rows_ = 0;
  other.cols_ = 0;
  other.data_buf_ = nullptr;
  other.tensor_data_step_ = 0;
}

template < MemoryAlignment _align >
ImageTensorBase<_align> &ImageTensorBase<_align>::operator=(const ImageTensorBase<_align> &other)
{
  if (this != &other)
  {
    releaseBuf();
    rows_ = other.rows_;
    cols_ = other.cols_;

    if (other.data_buf_)
      dataDeepCopy(other);
  }
  return *this;
}

template < MemoryAlignment _align >
ImageTensorBase<_align> &ImageTensorBase<_align>::operator=(ImageTensorBase<_align> &&other)
{
  if (this != &other)
  {
    releaseBuf();

    rows_ = other.rows_;
    cols_ = other.cols_;
    data_ = std::move(other.data_);
    data_buf_ = other.data_buf_;
    tensor_data_step_ = other.tensor_data_step_;

    other.rows_ = 0;
    other.cols_ = 0;
    other.data_buf_ = nullptr;
    other.tensor_data_step_ = 0;
  }
  return *this;
}

template < MemoryAlignment _align >
ImageTensorBase<_align >::~ImageTensorBase()
{
  releaseBuf();
}

template < MemoryAlignment _align >
void ImageTensorBase<_align >::create (int rows, int cols, int depth, int data_type )
{
  rows_ = rows;
  cols_ = cols;
  
  releaseBuf();
  data_.clear();
  data_.reserve( depth );

  // Element size in byte
  int elem_size = int(CV_ELEM_SIZE((data_type & CV_MAT_TYPE_MASK)));
  // Data step for each (aligned) row
  int data_step = cols_ * elem_size;
  if( data_step%_align )
    data_step += _align - data_step%_align;

  // Data step for each 2D matrix of the tensor
  tensor_data_step_ = rows_ * data_step;
  // Allocate just one memory portion for the whole vector of tensors
  data_buf_ = CV_EXT_ALIGNED_MALLOC (tensor_data_step_*depth, (size_t)_align );
  char *tensor_data_chunk = (char *)data_buf_;

  for( int i = 0; i < depth; i++ )
  {
    data_.push_back( Mat(rows_ , cols_, data_type, tensor_data_chunk, data_step ) );
    tensor_data_chunk += tensor_data_step_;
  }
}

template < MemoryAlignment _align >
void ImageTensorBase<_align >::releaseBuf()
{
  if( data_buf_ )
    CV_EXT_ALIGNED_FREE( data_buf_ );
  data_buf_ = nullptr;
}

template < MemoryAlignment _align >
void ImageTensorBase<_align >::dataDeepCopy(const ImageTensorBase<_align> &other)
{
  int depth = other.data_.size();
  size_t data_size = tensor_data_step_*depth;
  data_buf_ = CV_EXT_ALIGNED_MALLOC(data_size, (size_t)_align);
  std::memcpy(data_buf_, other.data_buf_, data_size);

  data_.clear();
  data_.reserve( depth );

  char* tensor_data_chunk = (char*)data_buf_;
  for( int i = 0; i < depth; i++ )
  {
    data_.push_back( Mat(rows_, cols_, other.data_[i].type(), tensor_data_chunk, data_[i].step ) );
    tensor_data_chunk += tensor_data_step_;
  }
}