from typing import Tuple
import numpy as np


def remove_statistical_outliers(
    points_3d: np.ndarray,
    colors_rgb: np.ndarray,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Удаляет одиночные шумовые 3D-выбросы (Open3D или SciPy)."""
    if len(points_3d) <= nb_neighbors + 1:
        return points_3d, colors_rgb

    try:
        import open3d as o3d

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points_3d)
        _, inlier_indices = cloud.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, std_ratio=std_ratio
        )
        index_array = np.asarray(inlier_indices, dtype=np.int64)
        print(f"Фильтр выбросов (Open3D): оставлено {len(index_array)} из {len(points_3d)} точек.")
        return points_3d[index_array], colors_rgb[index_array]
    except ImportError:
        pass

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(points_3d)
        distances, _ = tree.query(points_3d, k=nb_neighbors + 1)
        mean_distances = np.mean(distances[:, 1:], axis=1)
        threshold = float(np.mean(mean_distances) + std_ratio * np.std(mean_distances))
        keep_mask = mean_distances <= threshold
        print(
            f"Фильтр выбросов (SciPy): оставлено {int(np.count_nonzero(keep_mask))} "
            f"из {len(points_3d)} точек."
        )
        return points_3d[keep_mask], colors_rgb[keep_mask]
    except ImportError:
        return points_3d, colors_rgb


def save_point_cloud_ply(filename: str, points_3d: np.ndarray, colors_rgb: np.ndarray) -> None:
    num_points = len(points_3d)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {num_points}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    clamped_colors = np.clip(colors_rgb, 0, 255).astype(np.int32)
    combined_data = np.hstack([points_3d, clamped_colors])
    with open(filename, "w", encoding="utf-8") as file_obj:
        file_obj.write(header)
        np.savetxt(file_obj, combined_data, fmt="%.3f %.3f %.3f %d %d %d")
    print(f"Объединённое 3D-облако сохранено в '{filename}' ({num_points} точек).")


def visualize_3d_point_cloud(
    points_3d: np.ndarray,
    colors_rgb: np.ndarray,
    axis_point: np.ndarray,
    axis_direction: np.ndarray,
) -> None:
    """Показывает 3D-облако и ось вращения в интерактивном окне Open3D или Matplotlib."""
    if len(points_3d) == 0:
        print("Нет точек для визуализации.")
        return

    center_shift = np.mean(points_3d, axis=0)
    centered_points = points_3d - center_shift
    centered_axis_point = axis_point - center_shift

    projections = (centered_points - centered_axis_point) @ axis_direction
    s_min = float(np.min(projections)) - 20.0
    s_max = float(np.max(projections)) + 20.0
    axis_end_start = centered_axis_point + s_min * axis_direction
    axis_end_finish = centered_axis_point + s_max * axis_direction

    try:
        import open3d as o3d

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(centered_points)
        cloud.colors = o3d.utility.Vector3dVector(colors_rgb.astype(np.float64) / 255.0)

        axis_line = o3d.geometry.LineSet()
        axis_line.points = o3d.utility.Vector3dVector(np.vstack([axis_end_start, axis_end_finish]))
        axis_line.lines = o3d.utility.Vector2iVector([[0, 1]])
        axis_line.colors = o3d.utility.Vector3dVector([[1.0, 0.0, 0.0]])

        print("Открываю Open3D (красная линия — ось вращения)...")
        o3d.visualization.draw_geometries([cloud, axis_line], window_name="Merged 3D Laser Scan")
        return
    except ImportError:
        pass

    import matplotlib.pyplot as plt

    print("Open3D не установлен — открываю 3D-график Matplotlib...")
    max_plot_points = 20000
    if len(centered_points) > max_plot_points:
        step = max(1, len(centered_points) // max_plot_points)
        plot_points = centered_points[::step]
        plot_colors = colors_rgb[::step] / 255.0
    else:
        plot_points = centered_points
        plot_colors = colors_rgb / 255.0

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    xs = plot_points[:, 0]
    ys = plot_points[:, 2]
    zs = -plot_points[:, 1]
    ax.scatter(xs, ys, zs, c=plot_colors, s=2, depthshade=True)

    ax.plot(
        [axis_end_start[0], axis_end_finish[0]],
        [axis_end_start[2], axis_end_finish[2]],
        [-axis_end_start[1], -axis_end_finish[1]],
        color="red",
        linewidth=2.5,
        label="Rotation Axis",
    )

    span = np.ptp(np.column_stack([xs, ys, zs]), axis=0)
    max_range = max(1.0, float(np.max(span)) / 2.0)
    mid_x = float(np.mean(xs))
    mid_y = float(np.mean(ys))
    mid_z = float(np.mean(zs))
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    ax.set_box_aspect([1, 1, 1])

    ax.set_xlabel("X (мм)")
    ax.set_ylabel("Глубина Z (мм)")
    ax.set_zlabel("Высота (мм)")
    ax.set_title(f"Merged 3D Point Cloud ({len(points_3d)} точек)")
    ax.legend()
    plt.tight_layout()
    plt.show()