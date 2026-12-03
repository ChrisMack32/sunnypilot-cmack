"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS

MAX_CAMERA_OFFSET = 0.35  # m, the settings' range

# Built-in baseline lateral shift per platform, in meters, ADDED to the user's "CameraOffset" param.
# Sign convention (same as CameraOffset): positive moves the car LEFT in the lane, negative moves it RIGHT.
# This lives in code (not in the param default) because manager_init() persists CameraOffset="0.0" on first boot,
# so changing a param default would never reach an already-installed device.
PLATFORM_CAMERA_OFFSET = {
  # 2023 Kia Sportage EX (non-SCC): route analysis showed the car riding ~7-8 in left of lane center on city roads and
  # ~3.5 in left on the highway, so shift ~3.9 in right (conservative, to not push right of center at highway speed).
  "KIA_SPORTAGE_5TH_GEN_NON_SCC": -0.10,
}


def get_platform_camera_offset(car_fingerprint) -> float:
  return float(PLATFORM_CAMERA_OFFSET.get(str(car_fingerprint), 0.0))


class CameraOffsetHelper:
  def __init__(self, base_offset: float = 0.0):
    self.base_offset = base_offset  # built-in per-platform baseline, see PLATFORM_CAMERA_OFFSET
    self.camera_offset = 0.0  # user's "CameraOffset" param
    self.actual_camera_offset = 0.0

  @property
  def target_offset(self) -> float:
    """Total shift we ease toward: baseline + user param, never beyond the settings' range."""
    return float(np.clip(self.base_offset + self.camera_offset, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET))

  @staticmethod
  def get_v_horizon(intrinsics, rpy_calib):
    cy = intrinsics[1, 2]
    if len(rpy_calib) == 3 and np.isfinite(rpy_calib).all():
      fy = intrinsics[1, 1]
      pitch = rpy_calib[1]
      return float(cy - fy * np.tan(pitch))
    return float(cy)

  @staticmethod
  def apply_camera_offset(model_transform, height, offset_param, v_horizon):
    shear = np.eye(3, dtype=np.float32)
    shear[0, 1] = offset_param / height
    shear[0, 2] = -offset_param / height * v_horizon
    model_transform = (shear @ model_transform).astype(np.float32)
    return model_transform

  def set_offset(self, offset):
    self.camera_offset = offset

  def load_offset(self, params):
    offset = params.get("CameraOffset", return_default=True)
    if offset is None or not np.isfinite(offset) or abs(offset) > MAX_CAMERA_OFFSET + 1e-6:  # older sunnypilot stored whole centimeters
      offset = 0.0
      params.put("CameraOffset", offset)
    self.set_offset(offset)

  def update(self, model_transform_main, model_transform_extra, sm, main_wide_camera, extra_wide_camera=True):
    self.actual_camera_offset = (0.9 * self.actual_camera_offset) + (0.1 * self.target_offset)
    dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
    height = sm["extrinsicsCalibration"].height[0] if sm['extrinsicsCalibration'].height else 1.22
    rpy_calib = sm['extrinsicsCalibration'].rpyCalib

    intrinsics_main = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
    v_horizon_main = self.get_v_horizon(intrinsics_main, rpy_calib)
    model_transform_main = self.apply_camera_offset(model_transform_main, height, self.actual_camera_offset, v_horizon_main)

    intrinsics_extra = dc.wide_road.intrinsics if extra_wide_camera else dc.narrow_road.intrinsics
    v_horizon_extra = self.get_v_horizon(intrinsics_extra, rpy_calib)
    model_transform_extra = self.apply_camera_offset(model_transform_extra, height, self.actual_camera_offset, v_horizon_extra)
    return model_transform_main, model_transform_extra
