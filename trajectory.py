import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

def optimize_trajectory(trajectory, n_points=50, eps=None, min_samples=3):
    """Optimize a trajectory by denoising, interpolating, and smoothing."""
    trajectory = np.array(trajectory)

    # Standardize before clustering.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(trajectory)

    # Auto-select DBSCAN eps using k-distance.
    if eps is None:
        neighbors = NearestNeighbors(n_neighbors=2)
        neighbors.fit(X_scaled)
        distances, _ = neighbors.kneighbors()
        k_distances = np.sort(distances[:, -1])
        eps = k_distances[int(len(k_distances) * 0.8)]

    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X_scaled)
    clean_points = trajectory[db.labels_ != -1]

    if len(clean_points) < 2:
        return trajectory, db.labels_

    original_time = np.linspace(0, 1, len(clean_points))
    target_time = np.linspace(0, 1, n_points)

    # Interpolate per dimension.
    interpolators = [
        interp1d(original_time, clean_points[:, i], kind='linear', fill_value='extrapolate')
        for i in range(3)
    ]
    interpolated = np.vstack([f(target_time) for f in interpolators]).T

    # Smooth the interpolated trajectory.
    smoothed = savgol_filter(interpolated, window_length=5, polyorder=2, axis=0)

    return smoothed

def scale_trajectory(trajectory, scaling_factor):
    """Scale a 3D trajectory around its first point."""
    trajectory = np.array(trajectory)
    initial_point = trajectory[0]
    translated_trajectory = trajectory - initial_point
    scaled_trajectory = translated_trajectory * scaling_factor
    scaled_trajectory += initial_point 
    return scaled_trajectory

def optimize_and_scale_trajectories(src_traj, rsv_traj, size_key="outdoor", src_scale=1, rsv_scale=1):
    """Optimize, scale, and center source/receiver trajectories in the room."""
    size_map = {
        "small": 10,
        "medium": 20,
        "large": 50,
        "outdoor": 200,
    }

    # Step 1: optimize source trajectory.
    src_traj = optimize_trajectory(src_traj, n_points=len(src_traj))

    # Step 2: scale both trajectories.
    src_traj = scale_trajectory(src_traj, src_scale)
    rsv_traj = scale_trajectory(rsv_traj, rsv_scale)

    # Step 3: compute bounding box covering all points.
    all_points = np.vstack((src_traj, rsv_traj))
    min_coords = np.min(all_points, axis=0)
    max_coords = np.max(all_points, axis=0)
    box_size = max_coords - min_coords

    # Step 4: set room size and box center.
    room_size = box_size + size_map[size_key]
    box_center = (min_coords + max_coords) / 2

    # Step 5: translate box to room center.
    room_center = room_size / 2
    translation_vector = room_center - box_center

    src_traj_aligned = src_traj + translation_vector
    rsv_traj_aligned = rsv_traj + translation_vector

    return src_traj_aligned, rsv_traj_aligned, room_size

def arc_length_interpolation(traj, n_points):
    """Arc-length interpolation with edge-case handling."""
    traj = np.array(traj)
    if len(traj) == 0:
        return np.zeros((n_points, 3))
    
    if len(traj) == 1:
        return np.tile(traj[0], (n_points, 1))
    
    diff = np.diff(traj, axis=0)
    seg_lens = np.linalg.norm(diff, axis=1)
    cum_length = np.insert(np.cumsum(seg_lens), 0, 0)
    
    if cum_length[-1] == 0:
        return np.linspace(traj[0], traj[-1], n_points)
    
    method = 'cubic' if len(traj) > 3 else 'linear'
    
    new_lengths = np.linspace(0, cum_length[-1], n_points)
    interpolated = np.zeros((n_points, 3))
    for i in range(3):
        interp_func = interp1d(cum_length, traj[:, i], kind=method, fill_value="extrapolate")
        interpolated[:, i] = interp_func(new_lengths)
    
    return interpolated

def arc_length_interpolation_with_directions(traj, directions, n_points):
    """Arc-length interpolation for trajectory and directions."""
    traj = np.asarray(traj)
    directions = np.asarray(directions)
    if len(traj) != len(directions):
        raise ValueError("traj and directions must have the same length")
    diffs = np.diff(traj, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_length = np.insert(np.cumsum(seg_lens), 0, 0)

    # Remove duplicate arc-lengths for interpolation stability.
    keep_mask = np.concatenate(([True], cum_length[1:] > cum_length[:-1]))
    traj = traj[keep_mask]
    directions = directions[keep_mask]
    cum_length = cum_length[keep_mask]

    if len(cum_length) == 1:
        return np.tile(traj[0], (n_points, 1)), np.tile(directions[0], (n_points, 1))
    
    new_lengths = np.linspace(0, cum_length[-1], n_points) if cum_length[-1] != 0 else np.zeros(n_points)
    
    # Interpolate trajectory.
    interp_traj = np.zeros((n_points, 3))
    for dim in range(3):
        if np.all(traj[:, dim] == traj[0, dim]):
            interp_traj[:, dim] = traj[0, dim]
        else:
            interp_func = interp1d(cum_length, traj[:, dim], kind='cubic' if len(traj) > 3 else 'linear')
            interp_traj[:, dim] = interp_func(new_lengths)
    
    # Interpolate directions.
    interp_dir = np.zeros((n_points, 3))
    for dim in range(3):
        if np.all(directions[:, dim] == directions[0, dim]):
            interp_dir[:, dim] = directions[0, dim]
        else:
            interp_func = interp1d(cum_length, directions[:, dim], kind='cubic' if len(directions) > 3 else 'linear')
            interp_dir[:, dim] = interp_func(new_lengths)
    
    return interp_traj, interp_dir

def draw_trajectory(src_traj, rsv_traj, normals=None, output_path=None, point_interval=100, x_range=None, y_range=None, z_range=None):
    src_traj = np.array(src_traj)
    rsv_traj = np.array(rsv_traj)
    
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(src_traj[:, 0], src_traj[:, 1], src_traj[:, 2], label='Source Trajectory')
    ax.plot(rsv_traj[:, 0], rsv_traj[:, 1], rsv_traj[:, 2], label='Receiver Trajectory')

    # Mark points at intervals.
    ax.scatter(src_traj[::point_interval, 0], src_traj[::point_interval, 1], src_traj[::point_interval, 2], color='red', marker='o')
    ax.scatter(rsv_traj[::point_interval, 0], rsv_traj[::point_interval, 1], rsv_traj[::point_interval, 2], color='blue', marker='x')

    # Draw mic pair positions.
    if normals is not None:
        n_points = len(src_traj)
        mic_sep = 0.17
        if len(normals) == 3:
            normals = np.tile(normals, (n_points, 1))
        
        for i in range(0, n_points, point_interval):
            normal = normals[i]
            if i > 0:
                prev_rcv_center = rsv_traj[i-1]
            else:
                prev_rcv_center = rsv_traj[i+1]
            rcv_center = rsv_traj[i]
            traj_vector = rcv_center - prev_rcv_center
            if np.linalg.norm(traj_vector) == 0:
                traj_vector = np.array([0, 0, 1])
            mic_offset = np.cross(normal, traj_vector)
            mic_offset = mic_offset / np.linalg.norm(mic_offset) * mic_sep / 2
            
            pos_rcv = np.stack([
                rcv_center + mic_offset,
                rcv_center - mic_offset
            ])  # (2,3)
            
            ax.scatter(pos_rcv[:, 0], pos_rcv[:, 1], pos_rcv[:, 2], color='green', marker='^')

    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title('Source and Receiver Trajectories')
    ax.legend()

    # Axis ranges.
    if x_range is not None:
        ax.set_xlim(x_range)
    if y_range is not None:
        ax.set_ylim(y_range)
    if z_range is not None:
        ax.set_zlim(z_range)

    # Set view angle.
    ax.view_init(elev=0, azim=90)

    if output_path is not None:
        plt.savefig(output_path)
    else:
        plt.show()

if __name__ == "__main__":
    src_traj = [[0,0,0], [1,1,1], [2,2,2], [3,3,3], [4,15,4], [5,5,5]]
    rsv_traj = [[0,0,0], [1,1,1], [2,2,2], [3,3,3], [4,4,4], [5,5,5]]
    n_points = 10

    optimized_src = optimize_trajectory(src_traj, n_points)
    optimized_rsv = optimize_trajectory(rsv_traj, n_points)

    print("Optimized src_traj (first 5 points):")
    print(np.array(optimized_src)[:5])
    print("\nOptimized rsv_traj (first 5 points):")
    print(np.array(optimized_rsv)[:5])