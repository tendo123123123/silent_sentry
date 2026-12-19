#ifndef UGV_ESTIMATION__FRAME_GEOMETRY_HPP_
#define UGV_ESTIMATION__FRAME_GEOMETRY_HPP_
#include <gtsam/geometry/Pose3.h>
namespace ugv_estimation {
struct LocalizationFrames {
    gtsam::Pose3 odom_to_base;
    gtsam::Pose3 map_to_odom;
};
// Use exactly the published odom pose when splitting the global pose into TFs.
// Subtracting a yaw-only pose and then publishing roll/pitch doubles the tilt.
inline LocalizationFrames localization_frames(const gtsam::Pose3& map_to_base,
                                              const gtsam::Pose3& wheel_odom) {
    const auto& r = map_to_base.rotation();
    gtsam::Pose3 odom_to_base(
        gtsam::Rot3::Ypr(wheel_odom.rotation().yaw(), r.pitch(), r.roll()),
        wheel_odom.translation());
    return {odom_to_base, map_to_base.compose(odom_to_base.inverse())};
}
}
#endif
