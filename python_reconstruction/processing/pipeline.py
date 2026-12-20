import numpy as np

from processing.helpers import (
    build_camera_to_world,
    calculate_intrinsics,
    camera_points_to_world,
    depth_to_point_cloud,
    unity_position_to_open3d,
)


def get_camera_transform(camera_metadata):
    """Build a camera-to-world transform from Unity camera metadata."""
    def vector3(key):
        vector = camera_metadata[key]
        return [vector["x"], vector["y"], vector["z"]]

    return build_camera_to_world(
        position=vector3("position"),
        right=vector3("right"),
        up=vector3("up"),
        forward=vector3("forward"),
    )


def reconstruct_single_camera(
    rgbd_frame,
    camera_metadata,
    stride=2,
    max_depth=50.0,
    return_pixels=False,
):
    """
    Convert one RGB-D frame into camera-space and world-space point clouds.

    The world-space points are expressed in the right-handed coordinate system
    used by Open3D (+X right, +Y up, +Z toward viewer).  The internal Unity
    left-handed → right-handed conversion (Z-flip) is applied inside
    camera_points_to_world so callers never need to handle it explicitly.

    The world-space points are currently used only for diagnostic visualization
    and multi-camera alignment experiments; they are not the final generated world.
    """
    rgb_frame = rgbd_frame["rgb"]
    depth_frame = rgbd_frame["depth"]
    height, width = depth_frame.shape

    if rgb_frame.shape[:2] != (height, width):
        raise ValueError("RGB and depth resolutions must match.")

    intrinsic_matrix = calculate_intrinsics(
        width=width,
        height=height,
        vertical_fov_degrees=camera_metadata["fov"],
    )

    pixels = None
    if return_pixels:
        points_camera, colors, pixels = depth_to_point_cloud(
            depth_frame=depth_frame,
            intrinsic_matrix=intrinsic_matrix,
            rgb_frame=rgb_frame,
            stride=stride,
            max_depth=max_depth,
            return_pixels=True,
        )
    else:
        points_camera, colors = depth_to_point_cloud(
            depth_frame=depth_frame,
            intrinsic_matrix=intrinsic_matrix,
            rgb_frame=rgb_frame,
            stride=stride,
            max_depth=max_depth,
        )

    transform = get_camera_transform(camera_metadata)
    # camera_points_to_world transforms to Unity world space and then
    # applies the Unity LH → Open3D RH conversion (Z-flip) internally.
    points_world = camera_points_to_world(points_camera, transform)

    result = {
        "camera_points": points_camera,
        "world_points": points_world,
        "colors": colors,
        "intrinsics": intrinsic_matrix,
        "camera_transform": transform,
    }
    if return_pixels:
        result["pixels"] = pixels
    return result


# Used only for Testing Purpose
def visualize_point_cloud(points, colors=None, camera_position=None, coordinate_space="world"):
    """Display a point cloud in Open3D, optionally marking the camera position."""
    import open3d as o3d

    if points is None or len(points) == 0:
        raise ValueError("No points available to visualize.")

    points = np.asarray(points, dtype=np.float64)
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)

    if colors is not None:
        colors = np.asarray(colors, dtype=np.float64)
        if colors.shape != points.shape:
            raise ValueError("Colors must have the same Nx3 shape as points.")
        point_cloud.colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))

    geometries = [point_cloud]

    if coordinate_space == "world":
        geometries.append(
            o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=1.0,
                origin=[0.0, 0.0, 0.0],
            )
        )

        if camera_position is not None:
            # Convert Unity world position to Open3D before placing the marker.
            camera_position_o3d = unity_position_to_open3d(camera_position)
            camera_marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.10)
            camera_marker.translate(camera_position_o3d)
            camera_marker.paint_uniform_color([1.0, 0.0, 0.0])
            geometries.append(camera_marker)

    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"Drushya - {coordinate_space.capitalize()}-Space Point Cloud",
        width=1280,
        height=720,
    )
