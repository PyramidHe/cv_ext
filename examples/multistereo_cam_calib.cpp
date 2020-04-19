#include <iostream>
#include <sstream>
#include <string>
#include <ctime>
#include <boost/program_options.hpp>

#include <opencv2/opencv.hpp>
#include <cv_ext/cv_ext.h>

#include "apps_utils.h"



int main()
{
  const cv::Size img_size(1024, 768);
  const cv::Size board_size(8,6);
  const float s_len = 0.04;
  const int num_cameras = 8;


  std::vector<cv_ext::PinholeCameraModel> cam_models(8);
  cam_models[0].readFromFile("intrinsics_c0.yml");
  cam_models[1].readFromFile("intrinsics_c1.yml");
  cam_models[2].readFromFile("intrinsics_c2.yml");
  cam_models[3].readFromFile("intrinsics_c3.yml");
  cam_models[4].readFromFile("intrinsics_c4.yml");
  cam_models[5].readFromFile("intrinsics_c5.yml");
  cam_models[6].readFromFile("intrinsics_c6.yml");
  cam_models[7].readFromFile("intrinsics_c7.yml");

  cv_ext::MultiStereoCameraCalibration calib(num_cameras);

  calib.setUseCheckerboardWhiteCircle(true);
  calib.setBoardSize(board_size);
  calib.setSquareSize(s_len);
  calib.setCamModels(cam_models);
  calib.setMaxNumIter(100);
  calib.setPyramidNumLevels(2);


  for( int i = 0; i < 140; i++ )
  {
    std::vector<std::string> names;

    for (int c = 0; c < 8; c++)
    {
      std::stringstream sstr;
      sstr << "/home/albe/Datasets/3dlimb/calib_data/c" << c << "/img_"<<std::setfill('0') << std::setw(6) << i<<".png";
      names.push_back(sstr.str());
    }
//    for (auto &s : names)
//      std::cout << s << std::endl;

    std::cout<< "Tuple "<<i<<"...";
    if( calib.addImageTupleFiles(names) )
      std::cout<< "done"<<std::endl;
    else
      std::cout<< "failed"<<std::endl;
  }

  std::cout<< "Calibrating ..."<<std::endl;

  calib.calibrate();

  std::cout<< "... Done"<<std::endl;
  std::vector < cv::Mat > est_r_mats, est_t_vecs;
  calib.getExtrinsicsParameters(est_r_mats, est_t_vecs );

  cv_ext::write3DTransf("extrinsics_c0.yml",est_r_mats[0], est_t_vecs[0] );
  cv_ext::write3DTransf("extrinsics_c1.yml",est_r_mats[1], est_t_vecs[1] );
  cv_ext::write3DTransf("extrinsics_c2.yml",est_r_mats[2], est_t_vecs[2] );
  cv_ext::write3DTransf("extrinsics_c3.yml",est_r_mats[3], est_t_vecs[3] );
  cv_ext::write3DTransf("extrinsics_c4.yml",est_r_mats[4], est_t_vecs[4] );
  cv_ext::write3DTransf("extrinsics_c5.yml",est_r_mats[5], est_t_vecs[5] );
  cv_ext::write3DTransf("extrinsics_c6.yml",est_r_mats[6], est_t_vecs[6] );
  cv_ext::write3DTransf("extrinsics_c7.yml",est_r_mats[7], est_t_vecs[7] );


  cv::Mat_<cv::Vec3b> rig_display_imgs(cam_models[0].imgHeight() / 2, cam_models[0].imgWidth());
  std::vector<cv::Mat> display_imgs(8);
  int step_x = cam_models[0].imgWidth() / 4, step_y = cam_models[0].imgHeight() / 4;
  for (int i = 0, start_x = 0; i < 4; i++, start_x += step_x)
    display_imgs[i] = rig_display_imgs(cv::Rect(start_x, 0, step_x, step_y));
  for (int i = 4, start_x = 0; i < 8; i++, start_x += step_x)
    display_imgs[i] = rig_display_imgs(cv::Rect(start_x, step_y, step_x, step_y));

  for(int i = 0; i < calib.numImageTuples(); i++)
  {
    std::vector <cv::Mat> cb_imgs;
    calib.getCornersImageTuple(i, cb_imgs);
    for( int j = 0; j < num_cameras; j++ )
      cv::resize(cb_imgs[j], display_imgs[j], display_imgs[j].size());

    cv_ext::showImage(rig_display_imgs, "", false);
  }
}
