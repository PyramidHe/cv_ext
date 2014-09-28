#include "cv_ext/image_inspection.h"
#include "cv_ext/simple_timer.h"
#include "cv_ext/debug_tools.h"

int main()
{
  cv::Mat test_img = cv::Mat ( cv::Size ( 1024, 768 ),
                               cv::DataType<uchar>::type, cv::Scalar(1) );
  
  int iter = 0;
  int n_pts = 10000000;
  std::vector<cv::Point> i_pts, e_pts;
  std::vector<int> lens;
  i_pts.resize(n_pts);
  e_pts.resize(n_pts);
  lens.resize(n_pts);
  cv_ext::SimpleTimer timer;  
  for( double direction = -M_PI/2; direction <= M_PI/2; direction+=M_PI/60)
  {
    timer.reset();
    cv_ext::IntegralImage<uchar> int_img( test_img, direction );
    std::cout<<"Elapsed time integral image computation: "<<timer.elapsedTimeMs()<<std::endl;
      
    for( int i = 0; i < n_pts; i++ )
    {
      int radius = rand()%100;
      cv::Point p0( rand()%test_img.cols, rand()%test_img.rows), 
                p1(radius*cos(direction), radius*sin(direction));
      int len = abs(p1.x) > abs(p1.y) ? abs(p1.x) + 1: abs(p1.y) + 1; 
      p1 += p0;
      
      i_pts[i] = p0;
      e_pts[i] = p1;
      lens[i] = len;
    }    

    timer.reset();
    for( int i = 0; i < n_pts; i++ )
    {
      double sum = int_img.getLineSum(i_pts[i], e_pts[i]);
      if(sum != std::numeric_limits< double >::max())
      {
        if(sum != lens[i])
          std::cout<<"Warning!!! IntegralImage::getLineSum() get "<<sum
                   <<" with a line of actual sum"<<lens[i]
                   <<" (direction :"<<direction<<" )"<<std::endl;
      }
    }
    std::cout<<"Elapsed time for "<<n_pts<<" segments : "<<timer.elapsedTimeMs()<<std::endl;
  }
   
  return 0;
}