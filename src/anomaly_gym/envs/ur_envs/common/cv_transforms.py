# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np


def rotation_from_accel(accell_data, return_degrees=False):
    ax, ay, az = np.abs(accell_data)
    angle_x = np.deg2rad(90) - np.arctan2(ay, az)  # offset by 90 degrees
    angle_z = np.arctan2(ax, np.sqrt(ay**2 + az**2))
    angle_y = 0
    if return_degrees:
        angle_x = np.degrees(angle_x)
        angle_y = np.degrees(angle_y)
        angle_z = np.degrees(angle_z)
    return np.array([angle_x, angle_y, angle_z])


def rotation_matrix_from_euler(roll, pitch, yaw):
    Rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    return R


def uvd_to_camera_coords(uvd, intrinsics):
    """Calculate camera coordinates"""
    u, v, d = uvd
    x = (u - intrinsics["ppx"]) * d / intrinsics["fx"]
    y = (v - intrinsics["ppy"]) * d / intrinsics["fy"]
    # y *= -1  # Invert y-axis
    return np.array([x, y, d])


def T_camera_to_world_coords(translation, rotation):
    """Transformation matrix from camera to world coordinates"""
    # translation is a numpy array [x, y, z]
    # rotation is a numpy array [roll, pitch, yaw]
    roll, pitch, yaw = rotation
    R = rotation_matrix_from_euler(roll, pitch, yaw)
    T = np.eye(4)  # Initialize a 4x4 identity matrix
    T[:3, :3] = R  # Set the rotation part
    T[:3, 3] = translation  # Set the translation part
    return T


def camera_to_world_coords(camera_point, extrinsics):
    # Create a 4x4 transformation matrix
    TMX = T_camera_to_world_coords(extrinsics["translation"], extrinsics["rotation"])
    # Convert to homogeneous coordinates
    camera_point_homogeneous = np.append(camera_point, 1)
    # Apply transformation
    world_point_homogeneous = TMX @ camera_point_homogeneous
    # Return as 3D world coordinates
    return world_point_homogeneous[:3]


def uvd_to_world_coords(uvd, cam_intrinsics, cam_extrinsics):
    center_camera_coords = uvd_to_camera_coords(uvd, cam_intrinsics)
    center_world_coords = camera_to_world_coords(center_camera_coords, cam_extrinsics)

    return center_world_coords
