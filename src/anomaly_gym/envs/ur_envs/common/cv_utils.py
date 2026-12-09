# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

# %%

import cv2
import numpy as np

from anomaly_gym.envs.ur_envs.common.cv_transforms import uvd_to_world_coords

# %%


def rgb2bgr(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def bgr2rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def find_contours(
    image: np.ndarray, lower: np.ndarray | None, upper: np.ndarray | None, min_area: int = 500
) -> list[np.ndarray]:
    # HSV (Hue, Saturation, Value) is better for color segmentation than RGB:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    if lower is None:
        lower = np.array([5, 100, 100])
    if upper is None:
        upper = np.array([25, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    # Clean mask
    kernel = np.ones((5, 5), np.uint8)
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_DILATE, kernel)

    # Contour detection
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]

    # Sort contours by area in descending order
    contours.sort(key=cv2.contourArea, reverse=True)

    return contours


def detect_color_box(
    image: np.ndarray, lower: np.ndarray | None = None, upper: np.ndarray | None = None
) -> tuple[np.ndarray | None, tuple[int, int] | None]:
    def get_center(points):
        # Compute center point (centroid)
        M = cv2.moments(points)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            center = (cx, cy)
        else:
            center = None
        return center

    contours = find_contours(image, lower, upper)

    if len(contours) == 0:
        return None, None

    cnt = contours[0]

    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    edge_points = approx.reshape(-1, 2)  # Flatten the contour points
    # if len(edge_points) < 4:
    #     return None, None  # Not enough points to form a box
    # if len(edge_points) > 4:
    #     return None, None  # More than 4 points, not a box
    center = get_center(approx)

    return edge_points, center


def draw_color_box(image: np.ndarray, edge_points: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    result = image.copy()
    cv2.drawContours(result, [edge_points], -1, (0, 255, 0), 2)
    for point in edge_points:
        cv2.circle(result, tuple(point), 3, (255, 0, 0), -1)
    cv2.circle(result, center, 5, (0, 0, 255), -1)
    return result


def add_text_line(image: np.ndarray, text: str, text_x: int = 0, text_y: int = 0) -> None:
    """add line of text below image"""
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    # text_x = (width - text_size[0]) // 2
    # text_y = height - bottom_offset  # Position text near the bottom of the image
    cv2.putText(image, text, (text_x, text_y), font, font_scale, (255, 0, 0), thickness)


def add_crosshair(image: np.ndarray, size: int = 50) -> np.ndarray:
    """Add a crosshair at the center of the image."""
    height, width = image.shape[:2]
    x = width // 2
    y = height // 2
    cv2.line(image, (x - size, y), (x + size, y), (0, 255, 0), 1)
    cv2.line(image, (x, y - size), (x, y + size), (0, 255, 0), 1)


def draw_coordinate_system(image, translation, rotation, scale=0.1):
    """Draw a coordinate system on the image based on translation(x, y, z) and rotation (roll, pitch, yaw)."""


def get_depth_at_point(depth_image, point, region_size=10):
    """Get average depth of pixels around a point in the depth image."""
    x, y = point
    # Define a small region around the point
    half_size = region_size // 2
    x_start = max(0, x - half_size)
    x_end = min(depth_image.shape[1], x + half_size)
    y_start = max(0, y - half_size)
    y_end = min(depth_image.shape[0], y + half_size)

    # Extract the region and compute the average depth
    region = depth_image[y_start:y_end, x_start:x_end]
    valid_depths = region[region > 0]  # Ignore invalid depth values (0)

    if valid_depths.size == 0:
        return np.nan  # No valid depths in the region

    return np.mean(valid_depths)  # Return the average depth


def detect_box(color_image, depth_image):
    edge_points, center = detect_color_box(color_image)
    depth = get_depth_at_point(depth_image, center)
    center_uvd = np.array([center[0], center[1], depth])
    return center_uvd


# %%
if __name__ == "__main__":
    from anomaly_gym.envs.ur_envs.interfaces import RealSenseInterface

    rs_interface = RealSenseInterface()
    extrinsics = rs_interface.extrinsics

    def nothing(x):
        pass

    # Create window and HSV trackbars
    cv2.namedWindow("Tuner")
    cv2.createTrackbar("Ext. X", "Tuner", -200, 200, nothing)
    cv2.createTrackbar("Ext. Y", "Tuner", -200, 200, nothing)
    cv2.createTrackbar("Ext. Z", "Tuner", -200, 200, nothing)
    cv2.createTrackbar("Rot. X", "Tuner", -360, 360, nothing)
    cv2.createTrackbar("Rot. Y", "Tuner", -360, 360, nothing)
    cv2.createTrackbar("Rot. Z", "Tuner", -360, 360, nothing)

    while True:
        # Get frame from RealSense camera
        color_image, depth_image = rs_interface.get_frame(postproc=False)
        rotation = rs_interface.get_device_rotation()

        # Get extrinsics from trackbars
        ext_x = cv2.getTrackbarPos("Ext. X", "Tuner") / 100.0
        ext_y = cv2.getTrackbarPos("Ext. Y", "Tuner") / 100.0
        ext_z = cv2.getTrackbarPos("Ext. Z", "Tuner") / 100.0
        rot_x = np.deg2rad(cv2.getTrackbarPos("Rot. X", "Tuner"))
        rot_y = np.deg2rad(cv2.getTrackbarPos("Rot. Y", "Tuner"))
        rot_z = np.deg2rad(cv2.getTrackbarPos("Rot. Z", "Tuner"))
        extrinsics = {"translation": [ext_x, ext_y, ext_z], "rotation": [rot_x, rot_y, rot_z]}

        color_image = rgb2bgr(color_image)  # Convert RGB to BGR for OpenCV

        edge_points, center = detect_color_box(color_image)
        if center is not None and edge_points is not None:
            depth = get_depth_at_point(depth_image, center)
            center_uvd = np.array([center[0], center[1], depth])
            box_world_coords = uvd_to_world_coords(center_uvd, rs_interface.intrinsics, extrinsics)
            color_image = draw_color_box(color_image, edge_points, center)
        else:
            box_world_coords = np.array([np.nan, np.nan, np.nan])
            depth = np.nan

        print(extrinsics)
        h, w = color_image.shape[:2]
        add_text_line(color_image, f"Center: {center}", text_y=h - 80)
        add_text_line(color_image, f"Depth: {depth:.3f}", text_y=h - 60)
        add_text_line(color_image, f"Box World Coords: {box_world_coords.round(3)}", text_y=h - 40)
        add_text_line(color_image, f"Rotation: {rotation.round(3)}", text_y=h - 20)

        add_crosshair(color_image)
        cv2.imshow("Detected Color", color_image)
        cv2.imshow("depth image", depth_image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Show the image with detected contours and center

# %%
