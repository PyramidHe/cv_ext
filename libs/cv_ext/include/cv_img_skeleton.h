#ifndef CV_IMG_SKELETON_H
#define CV_IMG_SKELETON_H

#include <opencv2/opencv.hpp>

namespace cv_ext
{
  /**
   * @brief Simple thinning algorithm
   * 
   * @param src Input image: it should be a binary (1 and 0 values) 8 bits single channel image. 
   *            In case, use the binarize flag.
   * @param dst Ouput (binary) image
   * @param binarize true if you want to binarize the input image, defaults to true.
   * @param thresh Threshold for the binarization, defaults to 0.
   * 
   * Implementation of the thinning algorithm presented in the paper 
   * "A Fast Parallel Algorithm for Thinning Digital Patterns"
   * T. Y. Zhang and C. Y. Suen
   * Communications of the ACM March 1984 Volume 27 Number 3
   */
  void morphThinning( cv::Mat &src, cv::Mat &dst, bool binarize = true, uchar thresh = 0 );
  
  
  /**
   * @brief Extract a (possibly not connected) graph from a binary skeleton
   * 
   * @param skeleton Input skeleton image: it should be a general, 0 and X values binary 
   *                 8 bits single channel image.
   * @param nodes Outout graph nodes
   * @param edges Outout graph edges, by means of a vecto of vectors of index
   * @param find_leafs true if you want to extract also the leaf nodes, defaults to true
   * @param min_dist minimum distance between nodes, it should be >= 1, default to 1
   */
  void graphExtraction( cv::Mat &skeleton, std::vector<cv::Point2f> &nodes, 
                        std::vector< std::vector<int> > &edges, 
                        bool find_leafs = true, int min_dist = 1 );
  
};

#endif // CV_IMG_SKELETON_H
