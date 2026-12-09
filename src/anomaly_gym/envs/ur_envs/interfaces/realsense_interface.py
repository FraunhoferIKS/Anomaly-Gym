# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

### heavily based on: https://github.com/IntelRealSense/librealsense/blob/master/wrappers/python/examples/opencv_viewer_example.py
### see doc here: https://intelrealsense.github.io/librealsense/python_docs/
import cv2
import numpy as np
import pyrealsense2 as rs

from anomaly_gym.envs.ur_envs.common.cv_transforms import rotation_from_accel
from anomaly_gym.envs.ur_envs.common.cv_utils import rgb2bgr


class RealSenseInterface:
    init_dispose_frames = 30  # number of frames to discard at the start

    def __init__(
        self,
        color=True,
        depth=True,
        accel=True,
        gyro=False,
        width=640,
        height=480,
        fps=30,
        extrinsics: dict | None = None,
    ):
        self.pipeline = rs.pipeline()
        config = rs.config()

        if color:
            config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        if depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        if accel:
            config.enable_stream(rs.stream.accel)
        if gyro:
            config.enable_stream(rs.stream.gyro)

        self.align = rs.align(rs.stream.color)

        # Start streaming
        self.profile = self.pipeline.start(config)
        self.streams = self.profile.get_streams()

        # Set fixed exposure (experiment with value, e.g., 100)
        color_sensor = self.profile.get_device().query_sensors()[1]
        color_sensor.set_option(rs.option.enable_auto_exposure, 0)
        color_sensor.set_option(rs.option.exposure, 100)

        for _ in range(self.init_dispose_frames):
            self.pipeline.wait_for_frames()

        if extrinsics is None:
            self.extrinsics = {
                "translation": [0.0, 0.6, 0.37],
                "rotation": [1.57 - 0.66, 3.1415, 0.0],
            }
        else:
            self.extrinsics = extrinsics

        self.intrinsics = self._get_intrinsics()

    def get_device_rotation(self):
        assert any(s.stream_type() == rs.stream.accel for s in self.streams)
        frameset: rs.composite_frame = self.pipeline.wait_for_frames()
        for frame in frameset:
            if (stream_type := frame.get_profile().stream_type()) == rs.stream.accel:
                accel_data = frame.as_motion_frame().get_motion_data()
                accel_data = [accel_data.x, accel_data.y, accel_data.z]
                device_rotation = rotation_from_accel(accel_data, return_degrees=False)
        return device_rotation

    def _get_intrinsics(self):
        assert any(s.stream_type() == rs.stream.color for s in self.streams)
        frameset: rs.composite_frame = self.pipeline.wait_for_frames()
        intr = frameset.get_color_frame().get_profile().as_video_stream_profile().get_intrinsics()
        device_intrinsics = {
            "fx": intr.fx,
            "fy": intr.fy,
            "ppx": intr.ppx,
            "ppy": intr.ppy,
            "coeffs": intr.coeffs,
        }
        return device_intrinsics

    def postprocess(self, img):
        img = self.center_crop(img, 480, 480)
        img = cv2.resize(img, (256, 256))
        return img

    def center_crop(self, image, target_height, target_width):
        h, w = image.shape[:2]
        start_x = (w - target_width) // 2
        start_y = (h - target_height) // 2
        return image[start_y : start_y + target_height, start_x : start_x + target_width]

    def get_frame(self, postproc=True) -> tuple[np.ndarray, np.ndarray]:
        # Wait for a coherent pair of frames: depth and color
        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        # scaling factor to use when converting from get_data() units to meters
        self.depth_units = depth_frame.get_units()

        # Convert images to numpy arrays
        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data()) * self.depth_units

        if postproc:
            color = self.postprocess(color)
            depth = self.postprocess(depth)

        return color, depth

    def show_frame(self, color_image, depth_image=None):
        # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
        bgr_img = rgb2bgr(color_image)
        if depth_image is not None:
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image / self.depth_units, alpha=0.03), cv2.COLORMAP_JET
            )
            img = np.hstack((bgr_img, depth_colormap))
        else:
            img = bgr_img
        cv2.imshow("Image", img)
        key = cv2.waitKey(1)
        if key & 0xFF == ord("q") or key == 27:
            cv2.destroyAllWindows()

    def close(self):
        # Stop streaming
        self.pipeline.stop()
