#ifndef SIM_RANGE_FINDER_2D_H
#define SIM_RANGE_FINDER_2D_H

#include <boost/shared_ptr.hpp>
#include <opencv2/opencv.hpp>

class SimRangeFinder2D
{
public:
  
  SimRangeFinder2D();
  ~SimRangeFinder2D();

  double getMinAngle() {return min_ang_; }
  double getMaxAngle() {return max_ang_; }
  double getAngleResolution() {return ang_res_; }
  double getMinRange() {return min_depth_; }
  double getMaxRange() {return max_depth_; }
  uchar getFreeSpaceValue() { return free_space_; }
  int getNumBeams() {return angles_.size(); }
  
  void setAngleRanges( double min_ang, double max_ang );
  void setAngleResolution( double ang_res );
  void setDepthRanges( double min_depth, double max_depth );
  void setMapValues( uchar free_space, uchar occupied_space );
  void setMap( cv::Mat &map );
  
  boost::shared_ptr< std::vector<double> >  getScanAngles();
  boost::shared_ptr< std::vector<double> >  getScan( cv::Point position, double orientation );
  
private:
  
  void update();
  double normlaizeAngle( double ang );
  
  double min_ang_, max_ang_;
  double ang_res_;
  double min_depth_, max_depth_;
  uchar free_space_, occupied_space_;
  
  std::vector<double> angles_;
  double max_r_;
  
  cv::Mat map_;
};

#endif // SIM_RANGE_FINDER_2D_H
