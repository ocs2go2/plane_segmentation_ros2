#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <convex_plane_decomposition/SegmentedPlaneProjection.h>
#include <convex_plane_decomposition_msgs/msg/planar_terrain.hpp>
#include <convex_plane_decomposition_ros/MessageConversion.h>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Color {
  float r;
  float g;
  float b;
  float a;
};

struct LegDefinition {
  const char* name;
  Eigen::Vector2d offset;
  Color color;
};

struct SurfacePoint {
  Eigen::Vector3d position;
  Eigen::Vector3d normal;
};

geometry_msgs::msg::Point toPoint(const Eigen::Vector3d& point) {
  geometry_msgs::msg::Point message;
  message.x = point.x();
  message.y = point.y();
  message.z = point.z();
  return message;
}

void setColor(visualization_msgs::msg::Marker& marker, const Color& color) {
  marker.color.r = color.r;
  marker.color.g = color.g;
  marker.color.b = color.b;
  marker.color.a = color.a;
}

double yawFromQuaternion(const geometry_msgs::msg::Quaternion& quaternion) {
  const double sinYaw = 2.0 *
                        (quaternion.w * quaternion.z +
                         quaternion.x * quaternion.y);
  const double cosYaw = 1.0 -
                        2.0 * (quaternion.y * quaternion.y +
                               quaternion.z * quaternion.z);
  return std::atan2(sinYaw, cosYaw);
}

double smoothStep(double value) {
  return value * value * (3.0 - 2.0 * value);
}

double cubicHermite(double startPosition, double startVelocity,
                    double endPosition, double endVelocity, double time,
                    double duration) {
  if (duration <= 0.0) {
    return endPosition;
  }
  const double phase = std::clamp(time / duration, 0.0, 1.0);
  const double phase2 = phase * phase;
  const double phase3 = phase2 * phase;
  const double h00 = 2.0 * phase3 - 3.0 * phase2 + 1.0;
  const double h10 = phase3 - 2.0 * phase2 + phase;
  const double h01 = -2.0 * phase3 + 3.0 * phase2;
  const double h11 = phase3 - phase2;
  return h00 * startPosition + h10 * duration * startVelocity +
         h01 * endPosition + h11 * duration * endVelocity;
}

double swingHeightAtPhase(double phase, double startHeight, double endHeight,
                          double swingHeight, double liftOffVelocity,
                          double touchDownVelocity, double duration) {
  const double apex = std::max(startHeight, endHeight) + swingHeight;
  if (phase <= 0.5) {
    return cubicHermite(startHeight, liftOffVelocity, apex, 0.0,
                        phase * duration, 0.5 * duration);
  }
  return cubicHermite(apex, 0.0, endHeight, touchDownVelocity,
                      (phase - 0.5) * duration, 0.5 * duration);
}

geometry_msgs::msg::Quaternion surfaceOrientation(double yaw,
                                                   Eigen::Vector3d normal) {
  if (normal.z() < 0.0) {
    normal = -normal;
  }
  normal.normalize();

  Eigen::Vector3d forward(std::cos(yaw), std::sin(yaw), 0.0);
  forward -= forward.dot(normal) * normal;
  if (forward.squaredNorm() < 1e-8) {
    forward = normal.unitOrthogonal();
  }
  forward.normalize();
  Eigen::Vector3d left = normal.cross(forward).normalized();

  Eigen::Matrix3d rotation;
  rotation.col(0) = forward;
  rotation.col(1) = left;
  rotation.col(2) = normal;
  const Eigen::Quaterniond orientation(rotation);

  geometry_msgs::msg::Quaternion message;
  message.x = orientation.x();
  message.y = orientation.y();
  message.z = orientation.z();
  message.w = orientation.w();
  return message;
}

}  // namespace

class FootholdSplineDemoNode final : public rclcpp::Node {
 public:
  FootholdSplineDemoNode() : Node("foothold_spline_demo") {
    cmdVelX_ = declare_parameter("cmd_vel_x", 0.3);
    horizon_ = declare_parameter("horizon", 6.0);
    halfCycle_ = declare_parameter("trot_half_cycle", 0.3);
    swingHeight_ = declare_parameter("swing_height", 0.08);
    liftOffVelocity_ = declare_parameter("lift_off_velocity", 0.05);
    touchDownVelocity_ = declare_parameter("touch_down_velocity", -0.1);
    baseHeight_ = declare_parameter("base_height", 0.35);
    maxProjectionDistance_ = declare_parameter("max_projection_distance", 0.30);
    samplesPerSwing_ = declare_parameter("samples_per_swing", 24);

    const std::string terrainTopic =
        declare_parameter<std::string>("terrain_topic", "/planar_terrain");
    const std::string poseTopic =
        declare_parameter<std::string>("pose_topic", "/initialpose");
    const std::string markerTopic = declare_parameter<std::string>(
        "marker_topic", "/foothold_spline_demo/markers");

    rclcpp::QoS markerQos(1);
    markerQos.transient_local().reliable();
    markerPublisher_ =
        create_publisher<visualization_msgs::msg::MarkerArray>(markerTopic,
                                                               markerQos);
    terrainSubscriber_ = create_subscription<
        convex_plane_decomposition_msgs::msg::PlanarTerrain>(
        terrainTopic, rclcpp::QoS(1),
        std::bind(&FootholdSplineDemoNode::terrainCallback, this,
                  std::placeholders::_1));
    poseSubscriber_ = create_subscription<
        geometry_msgs::msg::PoseWithCovarianceStamped>(
        poseTopic, rclcpp::QoS(10),
        std::bind(&FootholdSplineDemoNode::poseCallback, this,
                  std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "Select '2D Pose Estimate' in RViz and drag an arrow on a "
                "planar region (vx=%.2f m/s, horizon=%.2f s).",
                cmdVelX_, horizon_);
  }

 private:
  void terrainCallback(
      const convex_plane_decomposition_msgs::msg::PlanarTerrain::SharedPtr
          message) {
    std::lock_guard<std::mutex> lock(mutex_);
    terrain_ = convex_plane_decomposition::fromMessage(*message);
    if (pendingPose_) {
      renderLocked(*pendingPose_, false);
    }
  }

  void poseCallback(
      const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr message) {
    std::lock_guard<std::mutex> lock(mutex_);
    pendingPose_ = *message;
    if (terrain_) {
      renderLocked(*pendingPose_, true);
    } else {
      RCLCPP_WARN(get_logger(),
                  "A start pose was received, but planar terrain is not ready "
                  "yet. It will be rendered after the first terrain message.");
    }
  }

  std::optional<double> elevationAt(const Eigen::Vector2d& xy) const {
    if (!terrain_) {
      return std::nullopt;
    }
    const auto& map = terrain_->gridMap;
    const grid_map::Position position(xy.x(), xy.y());
    if (!map.isInside(position)) {
      return std::nullopt;
    }

    static const std::array<const char*, 3> layerCandidates{
        "elevation", "elevation_before_postprocess", "elevation_raw"};
    for (const char* layer : layerCandidates) {
      if (!map.exists(layer)) {
        continue;
      }
      const double value = map.atPosition(layer, position);
      if (std::isfinite(value)) {
        return value;
      }
    }
    return std::nullopt;
  }

  std::optional<SurfacePoint> projectToTerrain(
      const Eigen::Vector2d& desiredXy) const {
    if (!terrain_ || terrain_->planarRegions.empty()) {
      return std::nullopt;
    }
    const auto elevation = elevationAt(desiredXy);
    if (!elevation) {
      return std::nullopt;
    }

    const Eigen::Vector3d query(desiredXy.x(), desiredXy.y(), *elevation);
    const auto projection =
        convex_plane_decomposition::getBestPlanarRegionAtPositionInWorld(
            query, terrain_->planarRegions,
            [](const Eigen::Vector3d&) { return 0.0; });
    if (projection.regionPtr == nullptr) {
      return std::nullopt;
    }
    const double xyError =
        (projection.positionInWorld.head<2>() - desiredXy).norm();
    if (xyError > maxProjectionDistance_) {
      return std::nullopt;
    }

    SurfacePoint result;
    result.position = projection.positionInWorld;
    result.normal = projection.regionPtr->transformPlaneToWorld.linear().col(2);
    if (result.normal.z() < 0.0) {
      result.normal = -result.normal;
    }
    return result;
  }

  visualization_msgs::msg::Marker baseMarker(
      const std_msgs::msg::Header& header, const std::string& markerNamespace,
      int id, int type) const {
    visualization_msgs::msg::Marker marker;
    marker.header = header;
    marker.ns = markerNamespace;
    marker.id = id;
    marker.type = type;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    return marker;
  }

  void appendFootMarker(visualization_msgs::msg::MarkerArray& output,
                        const std_msgs::msg::Header& header, int id,
                        const LegDefinition& leg, const SurfacePoint& foothold,
                        double yaw, bool initial) const {
    auto marker = baseMarker(header, "footholds", id,
                             visualization_msgs::msg::Marker::CUBE);
    marker.pose.position = toPoint(foothold.position + 0.012 * foothold.normal);
    marker.pose.orientation = surfaceOrientation(yaw, foothold.normal);
    marker.scale.x = 0.10;
    marker.scale.y = 0.055;
    marker.scale.z = 0.018;
    Color color = leg.color;
    color.a = initial ? 0.55F : 0.95F;
    setColor(marker, color);
    output.markers.push_back(std::move(marker));
  }

  void appendSwingSpline(visualization_msgs::msg::MarkerArray& output,
                         const std_msgs::msg::Header& header, int id,
                         const LegDefinition& leg,
                         const SurfacePoint& start,
                         const SurfacePoint& target, double visiblePhase) const {
    auto marker = baseMarker(header, std::string("swing_") + leg.name, id,
                             visualization_msgs::msg::Marker::LINE_STRIP);
    marker.scale.x = 0.018;
    setColor(marker, leg.color);

    const int samples = std::max(4, samplesPerSwing_);
    const int visibleSamples =
        std::max(2, static_cast<int>(std::ceil(samples * visiblePhase)) + 1);
    marker.points.reserve(visibleSamples);
    for (int sample = 0; sample < visibleSamples; ++sample) {
      const double phase = visiblePhase * static_cast<double>(sample) /
                           static_cast<double>(visibleSamples - 1);
      Eigen::Vector3d point =
          start.position + smoothStep(phase) *
                               (target.position - start.position);
      point.z() = swingHeightAtPhase(
          phase, start.position.z(), target.position.z(), swingHeight_,
          liftOffVelocity_, touchDownVelocity_, halfCycle_);
      marker.points.push_back(toPoint(point));
    }
    output.markers.push_back(std::move(marker));
  }

  void appendReferencePath(visualization_msgs::msg::MarkerArray& output,
                           const std_msgs::msg::Header& header,
                           const Eigen::Vector2d& startXy,
                           const Eigen::Vector2d& heading) const {
    auto path = baseMarker(header, "base_reference", 0,
                           visualization_msgs::msg::Marker::LINE_STRIP);
    path.scale.x = 0.025;
    setColor(path, {0.0F, 0.45F, 0.75F, 0.95F});

    constexpr int kPathSamples = 50;
    for (int sample = 0; sample <= kPathSamples; ++sample) {
      const double time = horizon_ * static_cast<double>(sample) /
                          static_cast<double>(kPathSamples);
      const Eigen::Vector2d xy = startXy + cmdVelX_ * time * heading;
      const auto elevation = elevationAt(xy);
      if (elevation) {
        path.points.push_back(
            toPoint(Eigen::Vector3d(xy.x(), xy.y(), *elevation + baseHeight_)));
      }
    }
    output.markers.push_back(std::move(path));

    const auto startSurface = projectToTerrain(startXy);
    const auto endSurface =
        projectToTerrain(startXy + cmdVelX_ * horizon_ * heading);
    if (startSurface && endSurface) {
      auto direction = baseMarker(header, "command", 0,
                                  visualization_msgs::msg::Marker::ARROW);
      direction.points = {
          toPoint(startSurface->position + 0.05 * startSurface->normal),
          toPoint(endSurface->position + 0.05 * endSurface->normal)};
      direction.scale.x = 0.035;
      direction.scale.y = 0.075;
      direction.scale.z = 0.10;
      setColor(direction, {0.05F, 0.05F, 0.05F, 1.0F});
      output.markers.push_back(std::move(direction));

    }
  }

  void renderLocked(
      const geometry_msgs::msg::PoseWithCovarianceStamped& poseMessage,
      bool reportSelection) {
    if (!terrain_) {
      return;
    }
    if (horizon_ <= 0.0 || cmdVelX_ <= 0.0 || halfCycle_ <= 0.0) {
      RCLCPP_ERROR(get_logger(),
                   "cmd_vel_x, horizon, and trot_half_cycle must be positive.");
      return;
    }

    const Eigen::Vector2d clickedXy(poseMessage.pose.pose.position.x,
                                    poseMessage.pose.pose.position.y);
    const auto projectedStart = projectToTerrain(clickedXy);
    if (!projectedStart) {
      if (reportSelection) {
        RCLCPP_WARN(get_logger(),
                    "The selected point (%.2f, %.2f) is not within %.2f m of "
                    "a valid planar region.",
                    clickedXy.x(), clickedXy.y(), maxProjectionDistance_);
      }
      return;
    }

    const double yaw = yawFromQuaternion(poseMessage.pose.pose.orientation);
    const Eigen::Vector2d heading(std::cos(yaw), std::sin(yaw));
    const Eigen::Vector2d left(-std::sin(yaw), std::cos(yaw));
    const Eigen::Vector2d baseStart = projectedStart->position.head<2>();

    const std::array<LegDefinition, 4> legs{{
        {"FL", {0.1934, 0.1420}, {0.90F, 0.20F, 0.18F, 1.0F}},
        {"FR", {0.1934, -0.1420}, {0.12F, 0.55F, 0.95F, 1.0F}},
        {"RL", {-0.1934, 0.1420}, {0.15F, 0.72F, 0.28F, 1.0F}},
        {"RR", {-0.1934, -0.1420}, {0.95F, 0.62F, 0.08F, 1.0F}},
    }};

    std_msgs::msg::Header header;
    header.frame_id = terrain_->gridMap.getFrameId();
    if (header.frame_id.empty()) {
      header.frame_id = poseMessage.header.frame_id.empty()
                            ? "odom"
                            : poseMessage.header.frame_id;
    }
    header.stamp = now();

    visualization_msgs::msg::MarkerArray output;
    auto clear = baseMarker(header, "clear", 0,
                            visualization_msgs::msg::Marker::CUBE);
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    output.markers.push_back(std::move(clear));

    appendReferencePath(output, header, baseStart, heading);

    std::array<std::optional<SurfacePoint>, 4> currentFootholds;
    int footholdId = 0;
    int splineId = 0;
    for (std::size_t legIndex = 0; legIndex < legs.size(); ++legIndex) {
      const auto& leg = legs[legIndex];
      const Eigen::Vector2d desired =
          baseStart + leg.offset.x() * heading + leg.offset.y() * left;
      currentFootholds[legIndex] = projectToTerrain(desired);
      if (currentFootholds[legIndex]) {
        appendFootMarker(output, header, footholdId++, leg,
                         *currentFootholds[legIndex], yaw, true);
      }
    }

    // GO2's configured trot alternates the diagonal pairs every 0.3 s.
    // During LF_RH contact, FR/RL swing; during RF_LH contact, FL/RR swing.
    const std::array<std::array<std::size_t, 2>, 2> swingPairs{{
        {{1, 2}},  // FR + RL
        {{0, 3}},  // FL + RR
    }};

    const int numberOfIntervals =
        static_cast<int>(std::ceil(horizon_ / halfCycle_));
    int validTouchdowns = 0;
    for (int interval = 0; interval < numberOfIntervals; ++interval) {
      const double startTime = interval * halfCycle_;
      if (startTime >= horizon_) {
        break;
      }
      const double touchdownTime = startTime + halfCycle_;
      const double visiblePhase =
          std::clamp((horizon_ - startTime) / halfCycle_, 0.0, 1.0);

      for (const std::size_t legIndex : swingPairs[interval % 2]) {
        if (!currentFootholds[legIndex]) {
          continue;
        }
        const auto& leg = legs[legIndex];
        const Eigen::Vector2d targetBase =
            baseStart + cmdVelX_ * touchdownTime * heading;
        const Eigen::Vector2d desiredTarget =
            targetBase + leg.offset.x() * heading + leg.offset.y() * left;
        const auto target = projectToTerrain(desiredTarget);
        if (!target) {
          continue;
        }

        appendSwingSpline(output, header, splineId++, leg,
                          *currentFootholds[legIndex], *target, visiblePhase);
        if (visiblePhase >= 1.0 - 1e-9) {
          appendFootMarker(output, header, footholdId++, leg, *target, yaw,
                           false);
          currentFootholds[legIndex] = target;
          ++validTouchdowns;
        }
      }
    }

    markerPublisher_->publish(output);
    if (reportSelection) {
      RCLCPP_INFO(get_logger(),
                  "Rendered a %.2f m terrain-following reference with %d "
                  "planned touchdowns from RViz pose (%.2f, %.2f, yaw %.1f "
                  "deg).",
                  cmdVelX_ * horizon_, validTouchdowns, baseStart.x(),
                  baseStart.y(), yaw * 180.0 / kPi);
    }
  }

  double cmdVelX_;
  double horizon_;
  double halfCycle_;
  double swingHeight_;
  double liftOffVelocity_;
  double touchDownVelocity_;
  double baseHeight_;
  double maxProjectionDistance_;
  int samplesPerSwing_;

  std::mutex mutex_;
  std::optional<convex_plane_decomposition::PlanarTerrain> terrain_;
  std::optional<geometry_msgs::msg::PoseWithCovarianceStamped> pendingPose_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
      markerPublisher_;
  rclcpp::Subscription<
      convex_plane_decomposition_msgs::msg::PlanarTerrain>::SharedPtr
      terrainSubscriber_;
  rclcpp::Subscription<
      geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
      poseSubscriber_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FootholdSplineDemoNode>());
  rclcpp::shutdown();
  return 0;
}
