#pragma once

#include <cv_ext/types.h>

namespace cv_ext
{
/**
 * @brief Utility class used to allocate cv::Mat with specific memory aligned (16, 32, 64, .. bytes)
 */ 
class AlignedMat : public cv::Mat
{
public:
    
  /**
   * @brief Empty constructor: the mat should be created using the method create()
   */  
  AlignedMat( MemoryAlignment align );
  
  /**
   * @brief Destructor: in case, release the manually allocated aigned memory
   */  
  virtual ~AlignedMat(){};
};

}
