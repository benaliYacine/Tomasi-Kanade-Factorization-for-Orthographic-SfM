import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.linalg import sqrtm
import cv2
import os
import glob
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from sklearn.preprocessing import MinMaxScaler
import matplotlib.cm as cm
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull


def load_images_and_track_features(
    image_folder, max_features=500, ratio_thresh=0.7, visualize=False
):
    print(f"Loading images from: {image_folder}")
    image_paths = sorted(
        glob.glob(os.path.join(image_folder, "*.jpg"))
        + glob.glob(os.path.join(image_folder, "*.png"))
    )

    if not image_paths:
        print(f"Error: No images found in folder {image_folder}")
        return None, 0, 0, [], [], [], []

    num_frames = len(image_paths)
    print(f"Found {num_frames} images.")

    if num_frames < 3:
        print("Error: Need at least 3 images for Tomasi-Kanade factorization.")
        return None, num_frames, 0, image_paths, [], [], []

    try:
        sift = cv2.SIFT_create(nfeatures=max_features)
    except AttributeError:
        print(
            "Error: cv2.SIFT_create() not found. Make sure you have 'opencv-contrib-python' installed."
        )
        print("Trying cv2.xfeatures2d.SIFT_create()...")
        try:
            sift = cv2.xfeatures2d.SIFT_create(nfeatures=max_features)
        except AttributeError:
            print("Error: SIFT not available in your OpenCV installation.")
            return None, num_frames, 0, image_paths, [], [], []

    keypoints_list = []
    descriptors_list = []
    loaded_images = []
    print("Detecting SIFT features...")
    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Warning: Could not load image {img_path}. Skipping.")
            continue
        loaded_images.append(cv2.imread(img_path))
        kp, des = sift.detectAndCompute(img, None)
        if des is None:
            des = np.array([], dtype=np.float32).reshape(0, 128)
            kp = []
        keypoints_list.append(kp)
        descriptors_list.append(des)
        print(f"  - Detected {len(kp)} keypoints in {os.path.basename(img_path)}")

    print("Matching features and tracking points across frames...")
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    all_tracks = []

    good_matches_list = []

    matches_01 = bf.knnMatch(descriptors_list[0], descriptors_list[1], k=2)
    good_matches_01 = []
    initial_kp_indices_0 = []
    initial_kp_indices_1 = []

    for m, n in matches_01:
        if m.distance < ratio_thresh * n.distance:
            good_matches_01.append(m)
            initial_kp_indices_0.append(m.queryIdx)
            initial_kp_indices_1.append(m.trainIdx)

    good_matches_list.append(good_matches_01)

    if not good_matches_01:
        print(
            "Error: No good initial matches found between frame 0 and 1. Cannot start tracking."
        )
        return None, num_frames, 0, image_paths, [], [], []

    current_tracks = {}
    next_kp_indices = {}

    for i, kp_idx_0 in enumerate(initial_kp_indices_0):
        kp_idx_1 = initial_kp_indices_1[i]
        pt0 = keypoints_list[0][kp_idx_0].pt
        pt1 = keypoints_list[1][kp_idx_1].pt
        track_id = len(all_tracks)
        all_tracks.append([pt0, pt1])
        current_tracks[kp_idx_1] = track_id

    print(f"  - Initial matches (0->1): {len(all_tracks)}")

    for f in range(1, num_frames - 1):
        print(f"  - Tracking from frame {f} to {f+1}...")
        matches_f_f1 = bf.knnMatch(descriptors_list[f], descriptors_list[f + 1], k=2)

        good_matches_f_f1 = []
        for m, n in matches_f_f1:
            if m.distance < ratio_thresh * n.distance:
                good_matches_f_f1.append(m)

        good_matches_list.append(good_matches_f_f1)

        new_tracks = {}
        lost_count = 0

        tracked_kp_indices_f = list(current_tracks.keys())
        if not tracked_kp_indices_f:
            print(f"Warning: All tracks lost before frame {f+1}.")
            break

        tracked_des_f = descriptors_list[f][tracked_kp_indices_f]

        matches_tracked_f1 = bf.knnMatch(tracked_des_f, descriptors_list[f + 1], k=2)

        good_matches_f_f1_indices = {}

        for i, (m, n) in enumerate(matches_tracked_f1):
            if m.distance < ratio_thresh * n.distance:
                original_kp_idx_f = tracked_kp_indices_f[m.queryIdx]
                kp_idx_f1 = m.trainIdx
                good_matches_f_f1_indices[original_kp_idx_f] = kp_idx_f1

        temp_next_tracks = {}
        for kp_idx_f, track_id in current_tracks.items():
            if kp_idx_f in good_matches_f_f1_indices:
                kp_idx_f1 = good_matches_f_f1_indices[kp_idx_f]
                pt_f1 = keypoints_list[f + 1][kp_idx_f1].pt
                all_tracks[track_id].append(pt_f1)
                temp_next_tracks[kp_idx_f1] = track_id
            else:
                all_tracks[track_id] = None
                lost_count += 1

        current_tracks = temp_next_tracks
        print(
            f"    - Points tracked to frame {f+1}: {len(current_tracks)} (Lost: {lost_count})"
        )

        if not current_tracks:
            print(f"Warning: All tracks lost at frame {f+1}.")
            break

    final_tracks = [
        track for track in all_tracks if track is not None and len(track) == num_frames
    ]
    num_tracked_points = len(final_tracks)

    print(f"Found {num_tracked_points} points tracked across all {num_frames} frames.")

    if num_tracked_points == 0:
        print("Error: No points were tracked consistently across all frames.")
        return None, num_frames, 0, image_paths, [], [], []

    points_2d_observed = np.zeros((2 * num_frames, num_tracked_points))
    for point_idx, track in enumerate(final_tracks):
        for frame_idx, point_coords in enumerate(track):
            u, v = point_coords
            points_2d_observed[frame_idx, point_idx] = u
            points_2d_observed[num_frames + frame_idx, point_idx] = v

    if visualize:
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)

        visualize_sift_features(image_paths, keypoints_list)

        visualize_feature_matches(image_paths, keypoints_list, good_matches_list)

        visualize_tracks(image_paths, final_tracks)

    return (
        points_2d_observed,
        num_frames,
        num_tracked_points,
        image_paths,
        keypoints_list,
        good_matches_list,
        final_tracks,
    )


def prepare_observation_matrix(points_2d, num_frames):
    print("Preparing observation matrix W...")
    num_points = points_2d.shape[1]
    W = np.copy(points_2d)

    for f in range(num_frames):
        u_f = W[f, :]
        v_f = W[num_frames + f, :]

        centroid_u = np.mean(u_f)
        centroid_v = np.mean(v_f)

        W[f, :] -= centroid_u
        W[num_frames + f, :] -= centroid_v

    print("Observation matrix W prepared.")
    return W


def svd_and_rank_approx(W, rank=3):
    print(f"Performing SVD and rank-{rank} approximation...")
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    U_k = U[:, :rank]
    Sigma_k_diag = s[:rank]
    Sigma_k = np.diag(Sigma_k_diag)
    Vt_k = Vt[:rank, :]
    print(f"Top {rank} singular values: {Sigma_k_diag}")
    print("SVD and rank approximation complete.")
    return U_k, Sigma_k, Vt_k


def factorize_and_resolve_ambiguity(U_k, Sigma_k, Vt_k, num_frames):
    print("Factorizing and resolving affine ambiguity...")
    rank = Sigma_k.shape[0]
    if rank != 3:
        print(
            f"Error: Expected rank 3, but got {rank}. Cannot resolve ambiguity with this method."
        )
        return None, None, None, None

    Sigma_sqrt = sqrtm(Sigma_k)
    M_hat = U_k @ Sigma_sqrt
    S_hat = Sigma_sqrt @ Vt_k

    num_constraints = 3 * num_frames
    A = np.zeros((num_constraints, 6))
    b = np.zeros(num_constraints)
    constraint_idx = 0

    for f in range(num_frames):
        m_hat_if = M_hat[f, :]
        m_hat_jf = M_hat[num_frames + f, :]

        A[constraint_idx, 0] = m_hat_if[0] ** 2
        A[constraint_idx, 1] = 2 * m_hat_if[0] * m_hat_if[1]
        A[constraint_idx, 2] = 2 * m_hat_if[0] * m_hat_if[2]
        A[constraint_idx, 3] = m_hat_if[1] ** 2
        A[constraint_idx, 4] = 2 * m_hat_if[1] * m_hat_if[2]
        A[constraint_idx, 5] = m_hat_if[2] ** 2
        b[constraint_idx] = 1
        constraint_idx += 1

        A[constraint_idx, 0] = m_hat_jf[0] ** 2
        A[constraint_idx, 1] = 2 * m_hat_jf[0] * m_hat_jf[1]
        A[constraint_idx, 2] = 2 * m_hat_jf[0] * m_hat_jf[2]
        A[constraint_idx, 3] = m_hat_jf[1] ** 2
        A[constraint_idx, 4] = 2 * m_hat_jf[1] * m_hat_jf[2]
        A[constraint_idx, 5] = m_hat_jf[2] ** 2
        b[constraint_idx] = 1
        constraint_idx += 1

        A[constraint_idx, 0] = m_hat_if[0] * m_hat_jf[0]
        A[constraint_idx, 1] = m_hat_if[0] * m_hat_jf[1] + m_hat_if[1] * m_hat_jf[0]
        A[constraint_idx, 2] = m_hat_if[0] * m_hat_jf[2] + m_hat_if[2] * m_hat_jf[0]
        A[constraint_idx, 3] = m_hat_if[1] * m_hat_jf[1]
        A[constraint_idx, 4] = m_hat_if[1] * m_hat_jf[2] + m_hat_if[2] * m_hat_jf[1]
        A[constraint_idx, 5] = m_hat_if[2] * m_hat_jf[2]
        b[constraint_idx] = 0
        constraint_idx += 1

    l_vec, residuals, rnk, s_val = np.linalg.lstsq(A, b, rcond=None)

    if rnk < 6:
        print(
            "Warning: Linear system for L is rank-deficient. Solution might be unstable."
        )

    L = np.zeros((rank, rank))
    L[0, 0] = l_vec[0]
    L[0, 1] = L[1, 0] = l_vec[1]
    L[0, 2] = L[2, 0] = l_vec[2]
    L[1, 1] = l_vec[3]
    L[1, 2] = L[2, 1] = l_vec[4]
    L[2, 2] = l_vec[5]

    try:
        Q = np.linalg.cholesky(L)
        print("Computed Q using Cholesky decomposition.")
    except np.linalg.LinAlgError:
        print("Warning: L is not positive definite. Attempting SVD fallback for Q.")
        try:
            U_L, s_L, _ = np.linalg.svd(L)
            s_L_sqrt = np.sqrt(np.maximum(s_L, 0))
            Q = U_L @ np.diag(s_L_sqrt)
            print("Computed Q using SVD decomposition of L.")
        except Exception as e:
            print(f"Error computing Q from L using SVD: {e}")
            print("Cannot resolve ambiguity. Returning None.")
            return None, None, None, None

    M_metric = M_hat @ Q
    try:
        Q_inv = np.linalg.inv(Q)
    except np.linalg.LinAlgError:
        print("Warning: Q is singular. Using pseudo-inverse.")
        Q_inv = np.linalg.pinv(Q)

    S_metric = Q_inv @ S_hat

    print("Ambiguity resolved.")
    return M_metric, S_metric, Q, L


def visualize_reconstruction(points_3d_reconstructed):
    if points_3d_reconstructed is None or points_3d_reconstructed.size == 0:
        print("No points to visualize.")
        return

    print("Visualizing results...")
    fig = plt.figure(figsize=(8, 8))

    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        points_3d_reconstructed[0, :],
        points_3d_reconstructed[1, :],
        points_3d_reconstructed[2, :],
        c="r",
        marker="^",
        label="Reconstructed",
    )
    ax.set_title("Reconstructed 3D Structure (Tomasi-Kanade)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()

    max_range = np.array(
        [
            points_3d_reconstructed[0, :].max() - points_3d_reconstructed[0, :].min(),
            points_3d_reconstructed[1, :].max() - points_3d_reconstructed[1, :].min(),
            points_3d_reconstructed[2, :].max() - points_3d_reconstructed[2, :].min(),
        ]
    ).max()
    mid_x = (
        points_3d_reconstructed[0, :].max() + points_3d_reconstructed[0, :].min()
    ) * 0.5
    mid_y = (
        points_3d_reconstructed[1, :].max() + points_3d_reconstructed[1, :].min()
    ) * 0.5
    mid_z = (
        points_3d_reconstructed[2, :].max() + points_3d_reconstructed[2, :].min()
    ) * 0.5
    ax.set_xlim(mid_x - max_range / 2.0, mid_x + max_range / 2.0)
    ax.set_ylim(mid_y - max_range / 2.0, mid_y + max_range / 2.0)
    ax.set_zlim(mid_z - max_range / 2.0, mid_z + max_range / 2.0)
    ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    plt.show()
    print("Visualization complete.")


def visualize_sift_features(
    image_paths, keypoints_list, output_dir="results/sift_features"
):
    print(f"Visualizing SIFT features for {len(image_paths)} images...")
    os.makedirs(output_dir, exist_ok=True)

    for i, (img_path, keypoints) in enumerate(zip(image_paths, keypoints_list)):
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_kp = cv2.drawKeypoints(
            img,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        img_kp_rgb = cv2.cvtColor(img_kp, cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        ax[0].imshow(img_rgb)
        ax[0].set_title(f"Original Image {i+1}")
        ax[0].axis("off")

        ax[1].imshow(img_kp_rgb)
        ax[1].set_title(f"SIFT Features ({len(keypoints)} points)")
        ax[1].axis("off")

        plt.tight_layout()
        plt.savefig(
            f"{output_dir}/sift_features_img{i+1}.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    print(f"SIFT visualizations saved to {output_dir}")


def visualize_feature_matches(
    image_paths, keypoints_list, matches_list, output_dir="results/feature_matches"
):
    print(f"Visualizing feature matches between {len(image_paths)-1} frame pairs...")
    os.makedirs(output_dir, exist_ok=True)

    for i in range(len(matches_list)):
        img1 = cv2.imread(image_paths[i])
        img2 = cv2.imread(image_paths[i + 1])

        matches_img = cv2.drawMatches(
            img1,
            keypoints_list[i],
            img2,
            keypoints_list[i + 1],
            matches_list[i],
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        matches_img_rgb = cv2.cvtColor(matches_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(12, 6))
        plt.imshow(matches_img_rgb)
        plt.title(
            f"Feature Matches: Frame {i+1} to Frame {i+2} ({len(matches_list[i])} matches)"
        )
        plt.axis("off")
        plt.savefig(
            f"{output_dir}/matches_frames_{i+1}_to_{i+2}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.show()

    print(f"Feature match visualizations saved to {output_dir}")


def visualize_tracks(image_paths, all_tracks, output_dir="results/tracks"):
    print(f"Visualizing {len(all_tracks)} tracks across {len(image_paths)} frames...")
    os.makedirs(output_dir, exist_ok=True)

    colors = cm.rainbow(np.linspace(0, 1, len(all_tracks)))

    for i, img_path in enumerate(image_paths):
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(10, 8))
        plt.imshow(img_rgb)

        for track_id, track in enumerate(all_tracks):
            if i < len(track):
                x, y = track[i]
                plt.plot(x, y, "o", color=colors[track_id], markersize=4, alpha=0.7)

        plt.title(f"Frame {i+1}: Tracked Points")
        plt.axis("off")
        plt.savefig(
            f"{output_dir}/tracks_frame_{i+1}.png", dpi=150, bbox_inches="tight"
        )
        plt.show()

    print(f"Track visualizations saved to {output_dir}")


def visualize_w_matrix(W, num_frames, output_dir="results/matrices"):
    print("Visualizing W matrix...")
    os.makedirs(output_dir, exist_ok=True)

    W_norm = MinMaxScaler().fit_transform(np.abs(W))

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(W_norm, cmap="viridis")
    ax.set_title("Observation Matrix W (Normalized)")

    ax.axhline(y=num_frames - 0.5, color="r", linestyle="-", linewidth=2)

    ax.set_xlabel("Points")
    ax.set_ylabel("Coordinates (x1...xF, y1...yF)")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Normalized Value")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/W_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()

    np.savetxt(f"{output_dir}/W_matrix.txt", W, fmt="%.6f")
    print(f"W matrix visualization saved to {output_dir}")


def visualize_svd_results(U, s, Vt, output_dir="results/matrices"):
    print("Visualizing SVD results...")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(s) + 1), s, "o-", linewidth=2, markersize=8)
    plt.yscale("log")
    plt.grid(True)
    plt.title("Singular Values")
    plt.xlabel("Index")
    plt.ylabel("Magnitude (log scale)")
    plt.savefig(f"{output_dir}/singular_values.png", dpi=150, bbox_inches="tight")
    plt.show()

    np.savetxt(f"{output_dir}/U_matrix.txt", U, fmt="%.6f")
    np.savetxt(f"{output_dir}/singular_values.txt", s, fmt="%.6f")
    np.savetxt(f"{output_dir}/Vt_matrix.txt", Vt, fmt="%.6f")


def visualize_metric_matrices(M_metric, S_metric, Q, L, output_dir="results/matrices"):
    print("Visualizing metric reconstruction matrices...")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 8))
    plt.imshow(
        M_metric,
        cmap="RdBu_r",
        vmin=-np.max(np.abs(M_metric)),
        vmax=np.max(np.abs(M_metric)),
    )
    plt.colorbar(label="Value")
    plt.title("Motion Matrix M")
    plt.xlabel("Component")
    plt.ylabel("Frame × Coordinate")
    plt.savefig(f"{output_dir}/M_metric_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    im1 = ax[0].imshow(
        Q, cmap="RdBu_r", vmin=-np.max(np.abs(Q)), vmax=np.max(np.abs(Q))
    )
    ax[0].set_title("Q Matrix (Corrective Transform)")
    plt.colorbar(im1, ax=ax[0])

    im2 = ax[1].imshow(
        L, cmap="RdBu_r", vmin=-np.max(np.abs(L)), vmax=np.max(np.abs(L))
    )
    ax[1].set_title("L = QQ^T Matrix")
    plt.colorbar(im2, ax=ax[1])

    plt.tight_layout()
    plt.savefig(f"{output_dir}/Q_L_matrices.png", dpi=150, bbox_inches="tight")
    plt.show()

    np.savetxt(f"{output_dir}/M_metric_matrix.txt", M_metric, fmt="%.6f")
    np.savetxt(f"{output_dir}/S_metric_matrix.txt", S_metric, fmt="%.6f")
    np.savetxt(f"{output_dir}/Q_matrix.txt", Q, fmt="%.6f")
    np.savetxt(f"{output_dir}/L_matrix.txt", L, fmt="%.6f")

    print(f"Metric reconstruction matrices saved to {output_dir}")


def create_surface_from_points(points_3d):
    print("Creating surface using Delaunay triangulation...")

    points = points_3d.T

    cov = np.cov(points.T)
    evals, evecs = np.linalg.eigh(cov)

    idx = np.argsort(evals)[::-1]
    evecs = evecs[:, idx]

    points_2d = points @ evecs[:, :2]

    tri = Delaunay(points_2d)
    return tri.simplices


def visualize_reconstructed_surface(
    points_3d, triangles, output_dir="results/3d_reconstruction"
):
    if points_3d is None or points_3d.size == 0:
        print("No points to visualize.")
        return

    print("Visualizing 3D surface...")
    os.makedirs(output_dir, exist_ok=True)

    points = points_3d.T

    fig = plt.figure(figsize=(15, 7))

    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c="r",
        marker="^",
        s=15,
        alpha=0.7,
        label="Points",
    )
    ax1.set_title("3D Point Cloud")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(122, projection="3d")

    ax2.scatter(
        points[:, 0], points[:, 1], points[:, 2], c="r", marker="^", s=15, alpha=0.3
    )

    if triangles is not None and len(triangles) > 0:
        triangle_vertices = np.array([points[triangle] for triangle in triangles])
        surface = Poly3DCollection(
            triangle_vertices, alpha=0.2, linewidths=0.3, edgecolors="k"
        )
        surface.set_facecolor("cyan")
        ax2.add_collection3d(surface)

    ax2.set_title("Reconstructed Surface")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    for ax in [ax1, ax2]:
        max_range = np.array(
            [
                points[:, 0].max() - points[:, 0].min(),
                points[:, 1].max() - points[:, 1].min(),
                points[:, 2].max() - points[:, 2].min(),
            ]
        ).max()

        mid_x = (points[:, 0].max() + points[:, 0].min()) * 0.5
        mid_y = (points[:, 1].max() + points[:, 1].min()) * 0.5
        mid_z = (points[:, 2].max() + points[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range / 2.0, mid_x + max_range / 2.0)
        ax.set_ylim(mid_y - max_range / 2.0, mid_y + max_range / 2.0)
        ax.set_zlim(mid_z - max_range / 2.0, mid_z + max_range / 2.0)
        ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.savefig(f"{output_dir}/3d_surface.png", dpi=200, bbox_inches="tight")
    plt.show()

    angles = [(0, 0), (45, 45), (90, 0), (0, 90)]
    for i, (elev, azim) in enumerate(angles):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(
            points[:, 0], points[:, 1], points[:, 2], c="r", marker="^", s=15, alpha=0.5
        )

        if triangles is not None and len(triangles) > 0:
            triangle_vertices = np.array([points[triangle] for triangle in triangles])
            surface = Poly3DCollection(
                triangle_vertices, alpha=0.25, linewidths=0.3, edgecolors="k"
            )
            surface.set_facecolor("cyan")
            ax.add_collection3d(surface)

        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"View angle: elevation={elev}°, azimuth={azim}°")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        max_range = np.array(
            [
                points[:, 0].max() - points[:, 0].min(),
                points[:, 1].max() - points[:, 1].min(),
                points[:, 2].max() - points[:, 2].min(),
            ]
        ).max()

        mid_x = (points[:, 0].max() + points[:, 0].min()) * 0.5
        mid_y = (points[:, 1].max() + points[:, 1].min()) * 0.5
        mid_z = (points[:, 2].max() + points[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range / 2.0, mid_x + max_range / 2.0)
        ax.set_ylim(mid_y - max_range / 2.0, mid_y + max_range / 2.0)
        ax.set_zlim(mid_z - max_range / 2.0, mid_z + max_range / 2.0)
        ax.set_box_aspect([1, 1, 1])

        plt.savefig(
            f"{output_dir}/3d_surface_view{i+1}.png", dpi=200, bbox_inches="tight"
        )
        plt.show()

    print(f"Surface visualization saved to {output_dir}")


if __name__ == "__main__":
    import os

    IMAGE_FOLDER = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "images/door"
    )
    # IMAGE_FOLDER = os.path.join(
    #     os.path.dirname(os.path.abspath(__file__)), "images/wall"
    # )
    # IMAGE_FOLDER = os.path.join(
    #     os.path.dirname(os.path.abspath(__file__)), "images/rock"
    # )
    MAX_FEATURES_PER_IMAGE = 100000
    SIFT_RATIO_THRESHOLD = 0.7  
    RANK = 3
    RESULTS_DIR = "results"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    (
        points_2d,
        num_frames,
        num_points,
        image_paths,
        keypoints_list,
        good_matches_list,
        final_tracks,
    ) = load_images_and_track_features(
        IMAGE_FOLDER,
        max_features=MAX_FEATURES_PER_IMAGE,
        ratio_thresh=SIFT_RATIO_THRESHOLD,
        visualize=True,
    )

    if points_2d is None or num_points == 0:
        print("\n--- SfM Process Failed: Could not track points ---")
    else:
        W = prepare_observation_matrix(points_2d, num_frames)

        visualize_w_matrix(W, num_frames)

        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        print(f"Full SVD singular values: {s}")

        visualize_svd_results(U, s, Vt)

        U_k, Sigma_k, Vt_k = svd_and_rank_approx(W, rank=RANK)

        M_reconstructed, S_reconstructed, Q_matrix, L_matrix = (
            factorize_and_resolve_ambiguity(U_k, Sigma_k, Vt_k, num_frames)
        )

        if S_reconstructed is not None:
            visualize_metric_matrices(
                M_reconstructed, S_reconstructed, Q_matrix, L_matrix
            )

            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(
                S_reconstructed[0, :],
                S_reconstructed[1, :],
                S_reconstructed[2, :],
                c="r",
                marker="^",
                label="Reconstructed",
            )
            ax.set_title("Reconstructed 3D Structure (Tomasi-Kanade)")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.legend()

            max_range = np.array(
                [
                    S_reconstructed[0, :].max() - S_reconstructed[0, :].min(),
                    S_reconstructed[1, :].max() - S_reconstructed[1, :].min(),
                    S_reconstructed[2, :].max() - S_reconstructed[2, :].min(),
                ]
            ).max()
            mid_x = (S_reconstructed[0, :].max() + S_reconstructed[0, :].min()) * 0.5
            mid_y = (S_reconstructed[1, :].max() + S_reconstructed[1, :].min()) * 0.5
            mid_z = (S_reconstructed[2, :].max() + S_reconstructed[2, :].min()) * 0.5
            ax.set_xlim(mid_x - max_range / 2.0, mid_x + max_range / 2.0)
            ax.set_ylim(mid_y - max_range / 2.0, mid_y + max_range / 2.0)
            ax.set_zlim(mid_z - max_range / 2.0, mid_z + max_range / 2.0)
            ax.set_box_aspect([1, 1, 1])

            os.makedirs(f"{RESULTS_DIR}/3d_reconstruction", exist_ok=True)
            plt.savefig(
                f"{RESULTS_DIR}/3d_reconstruction/3d_points.png",
                dpi=200,
                bbox_inches="tight",
            )
            plt.show()

            print("\n--- Creating 3D Surface ---")

            triangles_delaunay = create_surface_from_points(S_reconstructed)
            visualize_reconstructed_surface(
                S_reconstructed,
                triangles_delaunay,
                output_dir=f"{RESULTS_DIR}/3d_reconstruction/surface",
            )

            print("\n--- Tomasi-Kanade SfM Process Finished ---")
            print(f"Reconstructed 3D points shape: {S_reconstructed.shape}")
            print(f"Reconstructed Motion matrix shape: {M_reconstructed.shape}")
            print(f"All results saved to {RESULTS_DIR} directory")
        else:
            print("\n--- SfM Process Failed: Could not resolve ambiguity ---")
