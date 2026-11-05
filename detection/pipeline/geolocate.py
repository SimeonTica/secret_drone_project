"""Pixel → ground coordinates (and ground → pixel for auto-labelling). Milestone D6.

Method (Person_Detection_Technical.md, section 9.1):
  1. ray in camera frame:  d_cam = K⁻¹ · [u, v, 1]ᵀ (after undistortion)
  2. rotate to world:      d_world = R_drone · R_gimbal · R_mount · d_cam
  3. march from the drone position along the ray until it meets the DEM.

Watch the frame conventions: ENU vs NED (PX4 uses NED), Euler rotation order,
degrees vs radians, and camera/IMU time sync.
"""


def pixel_to_ground(u, v, drone_pose, camera, dem):
    raise NotImplementedError("D6")


def ground_to_pixel(lat, lon, drone_pose, camera, dem):
    """Inverse projection, e.g. volunteer GPS track → expected position in a frame."""
    raise NotImplementedError("D6")
