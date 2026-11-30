// Causal, single-threaded OpenVINS adapter. Transforms apply to the EuRoC IMU body.
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "utils/opencv_yaml_parse.h"
#include <opencv2/imgcodecs.hpp>
#include <Eigen/Geometry>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

template<class M> void array(std::ostream &out, const M &a) {
  out << "[";
  for (int i = 0; i < a.rows(); ++i) {
    if (i) out << ",";
    if (a.cols() != 1) out << "[";
    for (int j = 0; j < a.cols(); ++j) {
      if (j) out << ",";
      out << a(i,j);
    }
    if (a.cols() != 1) out << "]";
  }
  out << "]";
}

int main(int argc, char **argv) try {
  if (argc != 7) throw std::runtime_error("usage: bridge config output mode seed first_ns end_ns");
  const std::string mode(argv[3]);
  if (mode!="seed" && mode!="trajectory") throw std::runtime_error("unknown mode");
  const int64_t first=std::stoll(argv[5]), end=std::stoll(argv[6]);
  auto parser=std::make_shared<ov_core::YamlParser>(argv[1]);
  ov_core::Printer::setPrintLevel("WARNING");
  ov_msckf::VioManagerOptions opts;
  opts.print_and_load(parser);
  if (!parser->successful() || !opts.init_options.init_dyn_use || opts.state_options.num_cameras!=2 ||
      opts.state_options.do_calib_camera_pose || opts.state_options.do_calib_camera_intrinsics ||
      opts.state_options.do_calib_camera_timeoffset)
    throw std::runtime_error("requires registered stereo dynamic-initializer fixed-calibration settings");
  opts.num_opencv_threads=1;
  opts.use_multi_threading_pubs=false;
  opts.use_multi_threading_subs=false;
  cv::setRNGSeed(std::stoi(argv[4]));
  ov_msckf::VioManager vio(opts);
  std::ofstream out(argv[2]);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(17) << "{\"protocol\":1,\"frame\":\"world_from_sensor\",\"mode\":\"" << mode << "\",\"rows\":[";
  int64_t stamp, prev_imu=INT64_MIN,prev_cam=INT64_MIN;
  char kind;
  Eigen::Vector3d gyro=Eigen::Vector3d::Zero();
  double imu_dt=0.;
  bool emitted=false;
  while (std::cin >> kind >> stamp) {
    if (stamp>end) throw std::runtime_error("future sample");
    const double t=double(stamp-first)*1e-9;
    if (kind=='I') {
      if (stamp<=prev_imu) throw std::runtime_error("IMU clock");
      if (prev_imu!=INT64_MIN) imu_dt=double(stamp-prev_imu)*1e-9;
      ov_core::ImuData v;
      v.timestamp=t;
      for (int i=0;i<3;++i) std::cin >> v.wm(i);
      for (int i=0;i<3;++i) std::cin >> v.am(i);
      if (!std::cin || !v.wm.allFinite() || !v.am.allFinite()) throw std::runtime_error("IMU sample");
      vio.feed_measurement_imu(v);
      prev_imu=stamp; gyro=v.wm;
      continue;
    }
    if (kind!='C' || stamp<=prev_cam || prev_imu>stamp) throw std::runtime_error("camera clock");
    prev_cam=stamp;
    ov_core::CameraData frame;
    frame.timestamp=t;
    for (int eye=0;eye<2;++eye) {
      std::string name; std::cin >> name;
      cv::Mat pixel=cv::imread(name,cv::IMREAD_GRAYSCALE);
      if (pixel.empty()) throw std::runtime_error("missing left or right image");
      frame.images.push_back(pixel);
      frame.masks.push_back(cv::Mat::zeros(pixel.size(),CV_8UC1));
      frame.sensor_ids.push_back(eye);
    }
    vio.feed_measurement_camera(frame);
    auto state=vio.get_state();
    if (stamp!=end || !vio.initialized() || state->_timestamp!=t) continue;
    auto imu=state->_imu;
    const Eigen::Matrix3d R=imu->Rot().transpose();
    const auto P=ov_msckf::StateHelper::get_marginal_covariance(state,{imu});
    if (P.rows()!=15 || !P.allFinite() || imu_dt<=0.) throw std::runtime_error("invalid IMU covariance");
    Eigen::Matrix<double,12,15> J=Eigen::Matrix<double,12,15>::Zero();
    J.block<3,3>(0,3).setIdentity(); J.block<3,3>(3,0)=R;
    J.block<3,3>(6,6).setIdentity(); J.block<3,3>(9,9)=-R;
    const Eigen::Vector3d world_omega=R*(gyro-imu->bias_g());
    Eigen::Matrix3d cross;
    cross << 0,-world_omega.z(),world_omega.y(),world_omega.z(),0,-world_omega.x(),
             -world_omega.y(),world_omega.x(),0;
    J.block<3,3>(9,0)=-cross*R;
    Eigen::Matrix<double,12,12> joint=J*P*J.transpose();
    joint.block<3,3>(9,9).diagonal().array()+=opts.imu_noises.sigma_w*opts.imu_noises.sigma_w/imu_dt;
    out << "{\"ns\":" << stamp << ",\"p_m\":"; array(out,imu->pos());
    out << ",\"q_xyzw\":"; array(out,Eigen::Quaterniond(R).normalized().coeffs().eval());
    out << ",\"v_world_m_s\":"; array(out,imu->vel());
    out << ",\"omega_sensor_rad_s\":"; array(out,(gyro-imu->bias_g()).eval());
    out << ",\"cov_world_p_theta_v_omega\":"; array(out,joint);
    out << "}]"; emitted=true;
    if (mode=="seed") {
      // Both error rotations use the IMU-local left JPL perturbation. Calibration is fixed.
      const int src[]={0,9,6,12,3};
      Eigen::Matrix<double,21,21> native=Eigen::Matrix<double,21,21>::Zero();
      for (int i=0;i<5;++i) for (int j=0;j<5;++j) native.block<3,3>(3*i,3*j)=P.block<3,3>(src[i],src[j]);
      out << ",\"error_covariance_21_frame\":\"native_body\",\"error_covariance_21\":"; array(out,native);
      out << ",\"gravity_m_s2\":" << opts.gravity_mag << ",\"gyro_bias\":"; array(out,imu->bias_g());
      out << ",\"acc_bias\":"; array(out,imu->bias_a());
    }
  }
  if (!emitted) out << "]";
  out << "}\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n"; return 1;
}
