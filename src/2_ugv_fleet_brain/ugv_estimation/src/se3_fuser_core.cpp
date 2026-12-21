/**
 * @file se3_fuser_core.cpp
 * @brief High-performance, ROS-independent SE(3) pose estimation core implementation.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#include "ugv_estimation/se3_fuser_core.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/NavState.h>

#include <chrono>
#include <cmath>

namespace ugv_estimation {

// Short-hand symbol helpers
using gtsam::symbol_shorthand::X; // Pose3 keys
using gtsam::symbol_shorthand::V; // Velocity keys
using gtsam::symbol_shorthand::B; // Bias keys

SE3FuserCore::SE3FuserCore(const FuserConfig& config)
    : config_(config),
      keyframe_index_(0),
      is_initialized_(false),
      current_pose_(gtsam::Pose3()),
      current_velocity_(gtsam::Vector3::Zero()),
      current_bias_(gtsam::imuBias::ConstantBias())
{
    gtsam::ISAM2Params params;
    params.relinearizeThreshold = 0.01;
    params.relinearizeSkip = 1;
    isam2_.reset(new gtsam::ISAM2(params));

    // Initialize IMU parameters
    // MakeSharedU(9.81) constructs parameters with vertical gravity along negative Z-axis.
    imu_params_ = gtsam::PreintegrationParams::MakeSharedU(9.81);

    // Accel noise density
    const double acc_var = config_.imu_accel_noise * config_.imu_accel_noise;
    imu_params_->setAccelerometerCovariance(gtsam::Matrix33::Identity() * acc_var);

    // Gyro noise density
    const double gyro_var = config_.imu_gyro_noise * config_.imu_gyro_noise;
    imu_params_->setGyroscopeCovariance(gtsam::Matrix33::Identity() * gyro_var);

    // Continuous-time integration covariance
    const double int_var = config_.imu_integration_noise * config_.imu_integration_noise;
    imu_params_->setIntegrationCovariance(gtsam::Matrix33::Identity() * int_var);

    // Set 2nd-order Coriolis to false for maximum computational efficiency on local scales
    imu_params_->setUse2ndOrderCoriolis(false);
    imu_params_->setOmegaCoriolis(gtsam::Vector3::Zero());

    // Create the preintegration buffer
    pim_ = std::unique_ptr<gtsam::PreintegratedImuMeasurements>(new gtsam::PreintegratedImuMeasurements(imu_params_, current_bias_));
}

void SE3FuserCore::initialize_graph(const gtsam::Rot3& initial_rotation)
{
    std::cout << "[TRACE] SE3FuserCore: Entering initialize_graph lock." << std::endl;
    std::lock_guard<std::mutex> lock(mtx_);
    if (is_initialized_) {
        return;
    }

    std::cout << "[TRACE] SE3FuserCore: Setting initial states." << std::endl;
    // Set starting states with initial orientation to compensate gravity correctly
    current_pose_ = gtsam::Pose3(initial_rotation, gtsam::Point3(0.0, 0.0, 0.0));
    current_velocity_ = gtsam::Vector3::Zero();
    current_bias_ = gtsam::imuBias::ConstantBias();

    std::cout << "[TRACE] SE3FuserCore: Configuring noise models." << std::endl;
    // Configure initial noise models
    auto pose_noise = gtsam::noiseModel::Isotropic::Sigma(6, config_.initial_pose_sigma);
    auto vel_noise = gtsam::noiseModel::Isotropic::Sigma(3, config_.initial_vel_sigma);
    auto bias_noise = gtsam::noiseModel::Isotropic::Sigma(6, config_.initial_bias_sigma);

    std::cout << "[TRACE] SE3FuserCore: Adding prior factors." << std::endl;
    // Add prior factors to mathematically anchor keyframe 0
    graph_.addPrior(X(0), current_pose_, pose_noise);
    graph_.addPrior(V(0), current_velocity_, vel_noise);
    graph_.addPrior(B(0), current_bias_, bias_noise);

    std::cout << "[TRACE] SE3FuserCore: Inserting initial values." << std::endl;
    // Add initial values for optimization
    initial_values_.insert(X(0), current_pose_);
    initial_values_.insert(V(0), current_velocity_);
    initial_values_.insert(B(0), current_bias_);

    std::cout << "[TRACE] SE3FuserCore: Defereing isam2_->update() until first IMU edge is added to prevent COLAMD segfault on disconnected graph." << std::endl;
    // DO NOT call isam2_->update() or clear the buffers! 
    // Leave the Priors in graph_ and initial_values_ so they are committed 
    // simultaneously with the first ImuFactor in add_global_correction().

    keyframe_index_ = 0;
    is_initialized_ = true;
    std::cout << "[TRACE] SE3FuserCore: initialize_graph COMPLETE." << std::endl;
}

void SE3FuserCore::add_imu_measurement(double dt, const Eigen::Vector3d& accel, const Eigen::Vector3d& gyro)
{
    std::lock_guard<std::mutex> lock(mtx_);
    if (!is_initialized_) {
        return;
    }
    pim_->integrateMeasurement(accel, gyro, dt);
    imu_sample_count_++;
}

gtsam::SharedNoiseModel SE3FuserCore::evaluate_slip_gate(double wheel_accel_x, double imu_accel_x, double /* wheel_yaw_delta */) const
{
    // Compare structural wheel acceleration with physical accelerometer measurement
    const double accel_diff = std::abs(wheel_accel_x - imu_accel_x);
    const bool is_slipping = (accel_diff > config_.slip_accel_threshold);

    // Initialize sigmas with base tight parameters
    Eigen::Matrix<double, 6, 1> sigmas = config_.odom_sigmas;

    // --- PURE IMU HEADING & 3D OBSERVABILITY ---
    // Wheel encoders ONLY measure longitudinal (forward) movement along the chassis.
    // They have absolutely zero observability over Roll, Pitch, lateral slip (Y), or vertical bounce (Z).
    // If we constrain these to 0 (which the flat 2D wheel_delta assumes), the Factor Graph 
    // will violently fight the IMU when the robot climbs a dune, resulting in massive fake biases.
    // We completely decouple all non-longitudinal constraints from the wheel factor.
    sigmas(0) = 1e6; // Ignore wheel Roll
    sigmas(1) = 1e6; // Ignore wheel Pitch
    sigmas(2) = 1e6; // Ignore wheel Yaw
    
    // sigmas(3) is Forward X (WE KEEP THIS!)
    
    sigmas(4) = 1e6; // Ignore wheel lateral Y
    sigmas(5) = 1e6; // Ignore wheel vertical Z

    if (is_slipping) {
        // Inflate the translational translation noise sigmas (indices 3, 4, 5) by the multiplier
        // This dynamically isolates the wheel factor from corrupting the graph during slippage.
        sigmas(3) *= config_.slip_cov_multiplier; // forward x
        sigmas(4) *= config_.slip_cov_multiplier; // lateral y
        sigmas(5) *= config_.slip_cov_multiplier; // vertical z
    }

    // Convert sigmas to a diagonal covariance matrix: Cov = diag(sigmas^2)
    Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Zero();
    covariance.diagonal().noalias() = sigmas.array().square().matrix();

    return gtsam::noiseModel::Gaussian::Covariance(covariance);
}

gtsam::Pose3 SE3FuserCore::add_global_correction(
    const gtsam::Pose3& trn_pose,
    const Eigen::Matrix<double, 6, 6>& trn_covariance,
    const gtsam::Pose3& wheel_delta,
    double wheel_accel_x,
    double imu_accel_x,
    const gtsam::Rot3& ahrs_rotation)
{
    std::cerr << "[DIAG] add_global_correction ENTER" << std::endl;
    std::lock_guard<std::mutex> lock(mtx_);
    const auto t_opt_start = std::chrono::steady_clock::now();
    last_corr_diag_ = {};
    if (!is_initialized_) {
        std::cerr << "[DIAG] add_global_correction: NOT INITIALIZED, returning" << std::endl;
        return gtsam::Pose3();
    }

    const uint64_t prev_idx = keyframe_index_;
    const uint64_t next_idx = keyframe_index_ + 1;
    last_corr_diag_.keyframe_idx = next_idx;
    last_corr_diag_.prev_opt_x = current_pose_.x();
    last_corr_diag_.prev_opt_y = current_pose_.y();
    last_corr_diag_.prev_opt_z = current_pose_.z();
    last_corr_diag_.prev_opt_yaw = current_pose_.rotation().yaw();
    last_corr_diag_.prev_vx = current_velocity_.x();
    last_corr_diag_.prev_vy = current_velocity_.y();
    last_corr_diag_.prev_vz = current_velocity_.z();
    last_corr_diag_.imu_preint_dt_s = pim_->deltaTij();
    last_corr_diag_.imu_sample_count = imu_sample_count_;
    last_corr_diag_.slip_active = (std::abs(wheel_accel_x - imu_accel_x) > config_.slip_accel_threshold);
    std::cerr << "[DIAG] add_global_correction: prev=" << prev_idx << " next=" << next_idx << std::endl;

    // 1. Predict state using IMU preintegration (guarded against long stationary/update gaps)
    std::cerr << "[DIAG] step 1: pim_->predict" << std::endl;
    const gtsam::Pose3 wheel_pred_pose = current_pose_.compose(wheel_delta);
    const double imu_dt = pim_->deltaTij();
    const bool imu_gap_too_long = (config_.max_imu_preint_dt_s > 0.0 && imu_dt > config_.max_imu_preint_dt_s);
    last_corr_diag_.imu_gap_guarded = imu_gap_too_long;

    gtsam::NavState anchor_state(current_pose_, current_velocity_);
    gtsam::NavState predicted_state = pim_->predict(anchor_state, current_bias_);
    last_corr_diag_.pred_x = predicted_state.pose().x();
    last_corr_diag_.pred_y = predicted_state.pose().y();
    last_corr_diag_.pred_z = predicted_state.pose().z();
    last_corr_diag_.pred_yaw = predicted_state.pose().rotation().yaw();
    last_corr_diag_.pred_vx = predicted_state.v().x();
    last_corr_diag_.pred_vy = predicted_state.v().y();
    last_corr_diag_.pred_vz = predicted_state.v().z();
    std::cerr << "[DIAG] step 1: predict DONE (imu_gap_too_long=" << imu_gap_too_long << ")" << std::endl;

    // 2. Add ImuFactor via emplace_shared (skip if long preintegration gap caused quadratic drift)
    const gtsam::Vector3 wheel_avg_vel_body =
        (imu_dt > 1e-3) ? gtsam::Vector3(wheel_delta.x() / imu_dt, 0.0, 0.0) : gtsam::Vector3(0.0, 0.0, 0.0);
    const gtsam::Vector3 wheel_avg_vel_map = wheel_pred_pose.rotation().rotate(wheel_avg_vel_body);
    const bool moving_during_gap = (std::abs(wheel_avg_vel_body.x()) > 0.05);
    last_corr_diag_.imu_gap_vel_from_wheel = (imu_gap_too_long && moving_during_gap);
    last_corr_diag_.trn_factor_enabled = config_.enable_trn_factors;

    if (!imu_gap_too_long) {
        std::cerr << "[DIAG] step 2: emplace ImuFactor" << std::endl;
        graph_.emplace_shared<gtsam::ImuFactor>(
            X(prev_idx), V(prev_idx),
            X(next_idx), V(next_idx),
            B(prev_idx), *pim_
        );
        std::cerr << "[DIAG] step 2: ImuFactor DONE" << std::endl;
    } else {
        // Never assume stationarity purely because terrain corrections were absent!
        // Use average wheel velocity rotated into map frame when moving, zero only when stopped.
        const gtsam::Vector3 gap_vel_prior = moving_during_gap ? wheel_avg_vel_map : gtsam::Vector3(0.0, 0.0, 0.0);
        auto vel_gap_noise = gtsam::noiseModel::Isotropic::Sigma(3, 0.5);
        graph_.addPrior<gtsam::Vector3>(V(next_idx), gap_vel_prior, vel_gap_noise);
        std::cerr << "[DIAG] step 2: ImuFactor SKIPPED (dt=" << imu_dt << "s > " << config_.max_imu_preint_dt_s
                  << "s); added " << (moving_during_gap ? "wheel-vel" : "zero-vel") << " anchor" << std::endl;
    }

    // 3. Add slip-gated wheel BetweenFactor via emplace_shared
    std::cerr << "[DIAG] step 3: evaluate_slip_gate" << std::endl;
    auto wheel_noise = evaluate_slip_gate(wheel_accel_x, imu_accel_x, wheel_delta.rotation().yaw());
    if (imu_gap_too_long && !config_.enable_trn_factors) {
        // Without either ImuFactor or a TRN prior, Y/Z/yaw would remain at 1e6 sigma
        // and cause IndeterminantLinearSystemException. Provide finite kinematic continuity.
        Eigen::Matrix<double, 6, 1> cont_sigmas;
        cont_sigmas << 1e6, 1e6, 0.15, std::max(0.25, config_.odom_sigmas(3)), 0.25, 0.25;
        Eigen::Matrix<double, 6, 6> cont_cov = Eigen::Matrix<double, 6, 6>::Zero();
        cont_cov.diagonal().noalias() = cont_sigmas.array().square().matrix();
        wheel_noise = gtsam::noiseModel::Gaussian::Covariance(cont_cov);
    }
    std::cerr << "[DIAG] step 3: emplace BetweenFactor<Pose3>" << std::endl;
    graph_.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
        X(prev_idx), X(next_idx), wheel_delta, wheel_noise);
    std::cerr << "[DIAG] step 3: BetweenFactor DONE" << std::endl;

    // 3.5 Add BetweenFactor for IMU Bias Random Walk
    std::cerr << "[DIAG] step 3.5: bias random walk" << std::endl;
    gtsam::Matrix66 bias_cov = gtsam::Matrix66::Zero();
    bias_cov.block<3,3>(0,0) = gtsam::Matrix33::Identity() * (config_.imu_accel_bias_noise * config_.imu_accel_bias_noise);
    bias_cov.block<3,3>(3,3) = gtsam::Matrix33::Identity() * (config_.imu_gyro_bias_noise * config_.imu_gyro_bias_noise);
    auto bias_noise_model = gtsam::noiseModel::Gaussian::Covariance(bias_cov);
    graph_.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(
        B(prev_idx), B(next_idx), gtsam::imuBias::ConstantBias(), bias_noise_model);
    std::cerr << "[DIAG] step 3.5: bias DONE" << std::endl;

    // 4. Add global TRN PriorFactor via emplace_shared (optional for terrain-disabled ablation)
    // gtsam::PriorFactor<Pose3> evaluates localCoordinates = Logmap(trn_pose.between(X)),
    // whose translational tangent axes lie in trn_pose's local (body) frame, whereas TRN
    // publishes planar XY covariance in world/map coordinates. Rotate the 3x3 translation
    // block (and any cross-covariance) by R_trn^T so anisotropic axes remain world-aligned
    // at nonzero robot headings.
    if (config_.enable_trn_factors) {
        std::cerr << "[DIAG] step 4: TRN prior" << std::endl;
        Eigen::Matrix<double, 6, 6> trn_cov_body = trn_covariance;
        const Eigen::Matrix3d R_trn_T = trn_pose.rotation().matrix().transpose();
        trn_cov_body.block<3, 3>(3, 3).noalias() =
            R_trn_T * trn_covariance.block<3, 3>(3, 3) * R_trn_T.transpose();
        trn_cov_body.block<3, 3>(0, 3).noalias() =
            trn_covariance.block<3, 3>(0, 3) * R_trn_T.transpose();
        trn_cov_body.block<3, 3>(3, 0).noalias() =
            R_trn_T * trn_covariance.block<3, 3>(3, 0);
        trn_cov_body = 0.5 * (trn_cov_body + trn_cov_body.transpose());
        auto trn_noise = gtsam::noiseModel::Gaussian::Covariance(trn_cov_body);
        graph_.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
            X(next_idx), trn_pose, trn_noise);
        std::cerr << "[DIAG] step 4: TRN prior DONE" << std::endl;
    } else {
        std::cerr << "[DIAG] step 4: TRN prior DISABLED (ablation mode)" << std::endl;
    }

    // 4.5 Add gravity-referenced orientation prior from AHRS filter.
    // Roll & pitch are anchored to gravity (0.05 rad). Non-magnetometer AHRS yaw is local-only
    // (0 deg at spawn) and must NOT fight world-frame TRN yaw unless ahrs_yaw_sigma is explicitly tightened.
    std::cerr << "[DIAG] step 4.5: AHRS orientation prior" << std::endl;
    auto ahrs_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.05, 0.05, config_.ahrs_yaw_sigma, 1e6, 1e6, 1e6).finished());
    gtsam::Pose3 ahrs_pose(ahrs_rotation, gtsam::Point3(0.0, 0.0, 0.0));
    graph_.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
        X(next_idx), ahrs_pose, ahrs_noise);
    std::cerr << "[DIAG] step 4.5: AHRS prior DONE" << std::endl;

    // 5. Insert initial value predictions (avoid feeding a diverged IMU prediction into iSAM2)
    std::cerr << "[DIAG] step 5: insert initial values" << std::endl;
    const double pred_div = (predicted_state.pose().translation() - wheel_pred_pose.translation()).norm();
    const bool use_wheel_init = imu_gap_too_long || !std::isfinite(pred_div) || pred_div > 3.0;
    initial_values_.insert(X(next_idx), use_wheel_init ? wheel_pred_pose : predicted_state.pose());
    initial_values_.insert(V(next_idx), use_wheel_init ? (moving_during_gap ? wheel_avg_vel_map : gtsam::Vector3(0.0, 0.0, 0.0)) : predicted_state.v());
    initial_values_.insert(B(next_idx), current_bias_);
    std::cerr << "[DIAG] step 5: initial values DONE, graph size=" << graph_.size() << " values size=" << initial_values_.size() << std::endl;

    // 6. Execute ISAM2 optimization update
    std::cerr << "[DIAG] step 6: isam2_->update()" << std::endl;
    last_corr_diag_.factor_count = graph_.size();
    try {
        isam2_->update(graph_, initial_values_);
    } catch (const std::exception& e) {
        last_corr_diag_.solver_error = e.what();
        std::cerr << "[ERROR] isam2_->update() exception: " << e.what() << std::endl;
        throw;
    }
    std::cerr << "[DIAG] step 6: isam2 update DONE" << std::endl;
    graph_.resize(0);
    initial_values_.clear();

    // 7. Extract the fully optimized states at next_idx
    std::cerr << "[DIAG] step 7: calculateEstimate" << std::endl;
    try {
        gtsam::Values results = isam2_->calculateEstimate();
        current_pose_ = results.at<gtsam::Pose3>(X(next_idx));
        current_velocity_ = results.at<gtsam::Vector3>(V(next_idx));
        current_bias_ = results.at<gtsam::imuBias::ConstantBias>(B(next_idx));
    } catch (const std::exception& e) {
        last_corr_diag_.solver_error = e.what();
        std::cerr << "[ERROR] calculateEstimate exception: " << e.what() << std::endl;
        throw;
    }
    std::cerr << "[DIAG] step 7: estimate DONE" << std::endl;

    last_corr_diag_.opt_x = current_pose_.x();
    last_corr_diag_.opt_y = current_pose_.y();
    last_corr_diag_.opt_z = current_pose_.z();
    last_corr_diag_.opt_yaw = current_pose_.rotation().yaw();
    last_corr_diag_.opt_vx = current_velocity_.x();
    last_corr_diag_.opt_vy = current_velocity_.y();
    last_corr_diag_.opt_vz = current_velocity_.z();
    last_corr_diag_.all_finite =
        std::isfinite(current_pose_.x()) && std::isfinite(current_pose_.y()) &&
        std::isfinite(current_pose_.z()) && std::isfinite(current_pose_.rotation().yaw()) &&
        current_velocity_.allFinite();
    last_corr_diag_.opt_duration_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_opt_start).count();

    // 8. Reset the preintegration buffer using the newly optimized bias
    pim_->resetIntegrationAndSetBias(current_bias_);
    imu_sample_count_ = 0;
    keyframe_index_ = next_idx;

    std::cerr << "[DIAG] add_global_correction COMPLETE, keyframe=" << keyframe_index_ << std::endl;
    // Return the new current_pose_
    return current_pose_;
}

gtsam::Pose3 SE3FuserCore::get_current_pose(const gtsam::Pose3& wheel_delta) const
{
    std::lock_guard<std::mutex> lock(mtx_);
    if (!is_initialized_) {
        return gtsam::Pose3();
    }
    // Use IMU preintegration for the changing terrain attitude. Wheel odometry
    // supplies the continuous displacement and yaw between graph keyframes;
    // integrating noisy acceleration as position made a stationary robot drift
    // whenever terrain matching withheld an update.
    gtsam::NavState anchor_state(current_pose_, current_velocity_);
    gtsam::NavState predicted_state = pim_->predict(anchor_state, current_bias_);

    const gtsam::Pose3 wheel_pose = current_pose_.compose(wheel_delta);
    const gtsam::Rot3 rotation = gtsam::Rot3::Ypr(
        wheel_pose.rotation().yaw(), predicted_state.pose().rotation().pitch(),
        predicted_state.pose().rotation().roll());
    return gtsam::Pose3(rotation, wheel_pose.translation());
}

Eigen::Vector3d SE3FuserCore::get_current_velocity(double wheel_vx) const
{
    std::lock_guard<std::mutex> lock(mtx_);
    if (!is_initialized_) {
        return Eigen::Vector3d::Zero();
    }
    // Return the actual wheel linear velocity in the body frame.
    // UGV is non-holonomic, so vy and vz are zero.
    return Eigen::Vector3d(wheel_vx, 0.0, 0.0);
}

gtsam::imuBias::ConstantBias SE3FuserCore::get_current_bias() const
{
    std::lock_guard<std::mutex> lock(mtx_);
    return current_bias_;
}

CorrectionDiagnostics SE3FuserCore::get_last_correction_diagnostics() const
{
    std::lock_guard<std::mutex> lock(mtx_);
    return last_corr_diag_;
}

void SE3FuserCore::reset_preintegration()
{
    std::lock_guard<std::mutex> lock(mtx_);
    if (!is_initialized_) {
        return;
    }
    // Lock the last predicted pose to prevent snapping back to the origin
    gtsam::NavState anchor_state(current_pose_, current_velocity_);
    gtsam::NavState predicted_state = pim_->predict(anchor_state, current_bias_);
    current_pose_ = predicted_state.pose();

    pim_->resetIntegrationAndSetBias(current_bias_);
    current_velocity_ = gtsam::Vector3::Zero();
}

void SE3FuserCore::update_config(const FuserConfig& config)
{
    std::lock_guard<std::mutex> lock(mtx_);
    config_ = config;

    // Update continuous integration parameters
    const double acc_var = config_.imu_accel_noise * config_.imu_accel_noise;
    imu_params_->setAccelerometerCovariance(gtsam::Matrix33::Identity() * acc_var);

    const double gyro_var = config_.imu_gyro_noise * config_.imu_gyro_noise;
    imu_params_->setGyroscopeCovariance(gtsam::Matrix33::Identity() * gyro_var);

    const double int_var = config_.imu_integration_noise * config_.imu_integration_noise;
    imu_params_->setIntegrationCovariance(gtsam::Matrix33::Identity() * int_var);
}

} // namespace ugv_estimation
