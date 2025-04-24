# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.linalg import sqrtm  # For matrix square root


# --- 0. Configuration & Synthetic Data Generation ---
def generate_synthetic_data(
    num_frames=10, num_points=50, noise_level=0.01, shape="pyramid"
):
    """
    Generates synthetic 3D points resembling a specific shape and their 2D orthographic projections
    across multiple frames with varying camera orientations.

    Args:
        num_frames (int): Number of camera views (frames).
        num_points (int): Number of 3D points in the scene.
        noise_level (float): Standard deviation of Gaussian noise added to 2D points.
        shape (str): The shape to generate ('cube', 'sphere', 'pyramid', 'helix')

    Returns:
        tuple: (
            points_3d_gt (np.ndarray): Ground truth 3D points (3 x N).
            points_2d_noisy (np.ndarray): Noisy 2D projections (2F x N).
            motion_gt (np.ndarray): Ground truth motion matrix (camera orientations) (2F x 3).
        )
    """
    print(
        f"Generating synthetic {shape} data: {num_frames} frames, {num_points} points..."
    )

    # Generate 3D points based on the selected shape
    if shape == "cube":
        # Generate points on the surface of a cube
        points_3d_gt = np.zeros((3, num_points))
        n_per_face = num_points // 6  # Points per face
        remaining = num_points - (n_per_face * 6)  # Remaining points

        points_used = 0
        for face in range(6):
            face_points = n_per_face + (1 if face < remaining else 0)

            if face < 2:  # Top and bottom faces (XY plane)
                x = np.random.uniform(-1, 1, face_points)
                y = np.random.uniform(-1, 1, face_points)
                z = np.ones(face_points) * (-1 if face == 0 else 1)
            elif face < 4:  # Front and back faces (XZ plane)
                x = np.random.uniform(-1, 1, face_points)
                y = np.ones(face_points) * (-1 if face == 2 else 1)
                z = np.random.uniform(-1, 1, face_points)
            else:  # Left and right faces (YZ plane)
                x = np.ones(face_points) * (-1 if face == 4 else 1)
                y = np.random.uniform(-1, 1, face_points)
                z = np.random.uniform(-1, 1, face_points)

            points_3d_gt[0, points_used : points_used + face_points] = x
            points_3d_gt[1, points_used : points_used + face_points] = y
            points_3d_gt[2, points_used : points_used + face_points] = z
            points_used += face_points

    elif shape == "sphere":
        # Generate points on a sphere
        phi = np.random.uniform(0, 2 * np.pi, num_points)
        costheta = np.random.uniform(-1, 1, num_points)
        theta = np.arccos(costheta)

        radius = 1.0
        x = radius * np.sin(theta) * np.cos(phi)
        y = radius * np.sin(theta) * np.sin(phi)
        z = radius * np.cos(theta)

        points_3d_gt = np.vstack((x, y, z))

    elif shape == "pyramid":
        # Generate points on a square pyramid
        base_points = int(0.8 * num_points)
        apex_region = num_points - base_points

        # Base (square)
        base_x = np.random.uniform(-1, 1, base_points)
        base_y = np.random.uniform(-1, 1, base_points)
        base_z = np.ones(base_points) * -1

        # Apex region (making sure there are points near the apex)
        heights = np.linspace(0, 1, apex_region)
        shrink_factors = 1 - heights
        apex_x = np.random.uniform(-1, 1, apex_region) * shrink_factors
        apex_y = np.random.uniform(-1, 1, apex_region) * shrink_factors
        apex_z = heights * 2 - 1  # Map to -1 to 1 range

        x = np.hstack((base_x, apex_x))
        y = np.hstack((base_y, apex_y))
        z = np.hstack((base_z, apex_z))

        points_3d_gt = np.vstack((x, y, z))

    elif shape == "helix":
        # Generate points on a helix
        t = np.linspace(0, 4 * np.pi, num_points)
        x = np.cos(t)
        y = np.sin(t)
        z = t / (4 * np.pi) * 2 - 1  # Normalize to [-1, 1]

        points_3d_gt = np.vstack((x, y, z))

    else:  # Default to random points
        points_3d_gt = (np.random.rand(3, num_points) - 0.5) * 2

    # Generate random camera orientations (rotation matrices)
    # We only need the first two rows (i, j vectors) for orthographic projection
    motion_gt = np.zeros((2 * num_frames, 3))
    all_points_2d = np.zeros((2 * num_frames, num_points))

    for f in range(num_frames):
        # Create a random rotation matrix R
        angle_x, angle_y, angle_z = np.random.rand(3) * 2 * np.pi
        Rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(angle_x), -np.sin(angle_x)],
                [0, np.sin(angle_x), np.cos(angle_x)],
            ]
        )
        Ry = np.array(
            [
                [np.cos(angle_y), 0, np.sin(angle_y)],
                [0, 1, 0],
                [-np.sin(angle_y), 0, np.cos(angle_y)],
            ]
        )
        Rz = np.array(
            [
                [np.cos(angle_z), -np.sin(angle_z), 0],
                [np.sin(angle_z), np.cos(angle_z), 0],
                [0, 0, 1],
            ]
        )
        R = Rz @ Ry @ Rx  # Combined rotation

        # The first two rows of R define the i and j vectors for the camera plane
        i_f = R[0, :]  # Shape (3,)
        j_f = R[1, :]  # Shape (3,)

        # Store ground truth motion
        motion_gt[f, :] = i_f
        motion_gt[num_frames + f, :] = j_f

        # Project 3D points orthographically onto the camera plane
        # u = i_f^T * P, v = j_f^T * P (ignoring translation as it's removed by centering)
        # Shape: (2, num_points)
        points_2d_frame = np.vstack((i_f @ points_3d_gt, j_f @ points_3d_gt))

        # Store the 2D points for this frame
        all_points_2d[f, :] = points_2d_frame[0, :]  # u coordinates
        all_points_2d[num_frames + f, :] = points_2d_frame[1, :]  # v coordinates

    # Add Gaussian noise to the 2D points
    noise = np.random.normal(0, noise_level, all_points_2d.shape)
    points_2d_noisy = all_points_2d + noise

    print(f"Synthetic {shape} data generated.")
    return points_3d_gt, points_2d_noisy, motion_gt


# --- 1. Prepare Observation Matrix W ---
def prepare_observation_matrix(points_2d, num_frames):
    """
    Calculates centroids, subtracts them, and forms the matrix W.

    Args:
        points_2d (np.ndarray): Observed 2D points (2F x N).
        num_frames (int): Number of frames (F).

    Returns:
        np.ndarray: The centroid-subtracted observation matrix W (2F x N).
    """
    print("Preparing observation matrix W...")
    num_points = points_2d.shape[1]
    W = np.copy(points_2d)  # Start with a copy

    # Calculate and subtract centroid for each frame
    for f in range(num_frames):
        # Extract u and v coordinates for frame f
        u_f = W[f, :]
        v_f = W[num_frames + f, :]

        # Calculate centroids
        centroid_u = np.mean(u_f)
        centroid_v = np.mean(v_f)

        # Subtract centroids
        W[f, :] -= centroid_u
        W[num_frames + f, :] -= centroid_v

    print("Observation matrix W prepared.")
    return W


# --- 2. Perform SVD and Rank-3 Approximation ---
def svd_and_rank_approx(W, rank=3):
    """
    Performs SVD on W and returns the rank-k approximation components.

    Args:
        W (np.ndarray): Observation matrix (2F x N).
        rank (int): The desired rank for approximation (typically 3 for SfM).

    Returns:
        tuple: (
            U_k (np.ndarray): Left singular vectors (2F x k).
            Sigma_k (np.ndarray): Diagonal matrix of singular values (k x k).
            Vt_k (np.ndarray): Right singular vectors transposed (k x N).
        )
    """
    print(f"Performing SVD and rank-{rank} approximation...")
    # Perform SVD using numpy.linalg.svd
    # compute_uv=True is default
    # full_matrices=False is more efficient as we only need top k
    U, s, Vt = np.linalg.svd(W, full_matrices=False)

    # Enforce rank-k constraint
    U_k = U[:, :rank]
    Sigma_k_diag = s[:rank]
    Sigma_k = np.diag(Sigma_k_diag)  # Create diagonal matrix
    Vt_k = Vt[:rank, :]

    print(f"Top {rank} singular values: {Sigma_k_diag}")
    print("SVD and rank approximation complete.")
    return U_k, Sigma_k, Vt_k


# --- 3. Factorization and Ambiguity Resolution ---
def factorize_and_resolve_ambiguity(U_k, Sigma_k, Vt_k, num_frames):
    """
    Factorizes into initial M, S and solves for the affine ambiguity Q.

    Args:
        U_k (np.ndarray): Left singular vectors (2F x k).
        Sigma_k (np.ndarray): Diagonal matrix of singular values (k x k).
        Vt_k (np.ndarray): Right singular vectors transposed (k x N).
        num_frames (int): Number of frames (F).

    Returns:
        tuple: (
            M_metric (np.ndarray): Final metric motion matrix (2F x k).
            S_metric (np.ndarray): Final metric structure matrix (k x N).
            Q (np.ndarray): The computed corrective matrix (k x k).
            L (np.ndarray): The computed L = QQ^T matrix (k x k).
        )
    """
    print("Factorizing and resolving affine ambiguity...")
    rank = Sigma_k.shape[0]

    # Initial factorization (up to affine ambiguity)
    # M_hat = U_k * sqrt(Sigma_k)
    # S_hat = sqrt(Sigma_k) * Vt_k
    Sigma_sqrt = sqrtm(Sigma_k)  # Use scipy's matrix square root
    M_hat = U_k @ Sigma_sqrt
    S_hat = Sigma_sqrt @ Vt_k

    # Solve for the affine ambiguity Q using metric constraints
    # We need to find a 3x3 matrix Q such that M_metric = M_hat * Q
    # satisfies the orthonormality constraints:
    # i_f^T * i_f = 1, j_f^T * j_f = 1, i_f^T * j_f = 0
    # Let L = Q * Q^T. L is symmetric positive definite.
    # The constraints become linear in the elements of L:
    # (m_hat_if^T) * L * (m_hat_if) = 1
    # (m_hat_jf^T) * L * (m_hat_jf) = 1
    # (m_hat_if^T) * L * (m_hat_jf) = 0
    # where m_hat_if and m_hat_jf are rows of M_hat

    # Construct the linear system Ax = b for the elements of L
    # L has 6 unique elements (L11, L12, L13, L22, L23, L33)
    num_constraints = 3 * num_frames
    A = np.zeros((num_constraints, rank * (rank + 1) // 2))  # 6 columns for rank 3
    b = np.zeros(num_constraints)

    constraint_idx = 0
    for f in range(num_frames):
        # Get rows corresponding to i_f and j_f from M_hat
        m_hat_if = M_hat[f, :]  # Shape (k,)
        m_hat_jf = M_hat[num_frames + f, :]  # Shape (k,)

        # Fill rows of A based on the constraints
        # Constraint 1: m_hat_if^T * L * m_hat_if = 1
        A[constraint_idx, 0] = m_hat_if[0] ** 2  # L11
        A[constraint_idx, 1] = 2 * m_hat_if[0] * m_hat_if[1]  # L12
        A[constraint_idx, 2] = 2 * m_hat_if[0] * m_hat_if[2]  # L13
        A[constraint_idx, 3] = m_hat_if[1] ** 2  # L22
        A[constraint_idx, 4] = 2 * m_hat_if[1] * m_hat_if[2]  # L23
        A[constraint_idx, 5] = m_hat_if[2] ** 2  # L33
        b[constraint_idx] = 1
        constraint_idx += 1

        # Constraint 2: m_hat_jf^T * L * m_hat_jf = 1
        A[constraint_idx, 0] = m_hat_jf[0] ** 2  # L11
        A[constraint_idx, 1] = 2 * m_hat_jf[0] * m_hat_jf[1]  # L12
        A[constraint_idx, 2] = 2 * m_hat_jf[0] * m_hat_jf[2]  # L13
        A[constraint_idx, 3] = m_hat_jf[1] ** 2  # L22
        A[constraint_idx, 4] = 2 * m_hat_jf[1] * m_hat_jf[2]  # L23
        A[constraint_idx, 5] = m_hat_jf[2] ** 2  # L33
        b[constraint_idx] = 1
        constraint_idx += 1

        # Constraint 3: m_hat_if^T * L * m_hat_jf = 0
        A[constraint_idx, 0] = m_hat_if[0] * m_hat_jf[0]  # L11
        A[constraint_idx, 1] = (
            m_hat_if[0] * m_hat_jf[1] + m_hat_if[1] * m_hat_jf[0]
        )  # L12
        A[constraint_idx, 2] = (
            m_hat_if[0] * m_hat_jf[2] + m_hat_if[2] * m_hat_jf[0]
        )  # L13
        A[constraint_idx, 3] = m_hat_if[1] * m_hat_jf[1]  # L22
        A[constraint_idx, 4] = (
            m_hat_if[1] * m_hat_jf[2] + m_hat_if[2] * m_hat_jf[1]
        )  # L23
        A[constraint_idx, 5] = m_hat_if[2] * m_hat_jf[2]  # L33
        b[constraint_idx] = 0
        constraint_idx += 1

    # Solve the linear system Ax = l_vec for l_vec using least squares
    l_vec, residuals, rnk, s_val = np.linalg.lstsq(A, b, rcond=None)

    # Reconstruct the symmetric matrix L from l_vec
    L = np.zeros((rank, rank))
    L[0, 0] = l_vec[0]
    L[0, 1] = L[1, 0] = l_vec[1]
    L[0, 2] = L[2, 0] = l_vec[2]
    L[1, 1] = l_vec[3]
    L[1, 2] = L[2, 1] = l_vec[4]
    L[2, 2] = l_vec[5]

    # Ensure L is positive definite (needed for Cholesky)
    # Add small identity * epsilon if needed, or use SVD decomposition of L
    try:
        # Compute Q using Cholesky decomposition: L = Q * Q^T
        # Note: numpy.linalg.cholesky returns lower triangular matrix C such that L = C C^T.
        # We need Q such that L = Q Q^T. If Q is upper triangular, Q = C^T.
        # If Q is lower triangular, Q = C. Let's assume Q is lower triangular.
        Q = np.linalg.cholesky(L)
        print("Computed Q using Cholesky decomposition.")
    except np.linalg.LinAlgError:
        print("Warning: L is not positive definite. Using SVD for Q.")
        # Fallback: Use SVD on L: L = U_L * S_L * V_L^T
        # Since L is symmetric positive semi-definite, U_L = V_L
        # L = U_L * S_L * U_L^T
        # We can choose Q = U_L * sqrt(S_L)
        U_L, s_L, _ = np.linalg.svd(L)
        Q = U_L @ np.diag(np.sqrt(s_L))

    # Compute the final metric motion and structure
    M_metric = M_hat @ Q
    # Need inverse of Q. If Q is singular, use pseudo-inverse
    try:
        Q_inv = np.linalg.inv(Q)
    except np.linalg.LinAlgError:
        print("Warning: Q is singular. Using pseudo-inverse.")
        Q_inv = np.linalg.pinv(Q)

    S_metric = Q_inv @ S_hat

    print("Ambiguity resolved.")
    return M_metric, S_metric, Q, L


# --- 4. Visualization ---
def visualize_results(points_3d_gt, points_3d_reconstructed):
    """
    Visualizes the ground truth and reconstructed 3D point clouds.

    Args:
        points_3d_gt (np.ndarray): Ground truth 3D points (3 x N).
        points_3d_reconstructed (np.ndarray): Reconstructed 3D points (3 x N).
    """
    print("Visualizing results...")
    fig = plt.figure(figsize=(12, 6))

    # Plot Ground Truth
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(
        points_3d_gt[0, :],
        points_3d_gt[1, :],
        points_3d_gt[2, :],
        c="b",
        marker="o",
        label="Ground Truth",
    )
    ax1.set_title("Ground Truth 3D Structure")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.legend()
    # Set equal aspect ratio for better visualization
    max_range = (
        np.array(
            [
                points_3d_gt[0, :].max() - points_3d_gt[0, :].min(),
                points_3d_gt[1, :].max() - points_3d_gt[1, :].min(),
                points_3d_gt[2, :].max() - points_3d_gt[2, :].min(),
            ]
        ).max()
        / 2.0
    )
    mid_x = (points_3d_gt[0, :].max() + points_3d_gt[0, :].min()) * 0.5
    mid_y = (points_3d_gt[1, :].max() + points_3d_gt[1, :].min()) * 0.5
    mid_z = (points_3d_gt[2, :].max() + points_3d_gt[2, :].min()) * 0.5
    ax1.set_xlim(mid_x - max_range, mid_x + max_range)
    ax1.set_ylim(mid_y - max_range, mid_y + max_range)
    ax1.set_zlim(mid_z - max_range, mid_z + max_range)

    # Plot Reconstructed
    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(
        points_3d_reconstructed[0, :],
        points_3d_reconstructed[1, :],
        points_3d_reconstructed[2, :],
        c="r",
        marker="^",
        label="Reconstructed",
    )
    ax2.set_title("Reconstructed 3D Structure (Tomasi-Kanade)")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.legend()
    # Set equal aspect ratio for better visualization
    max_range_rec = (
        np.array(
            [
                points_3d_reconstructed[0, :].max()
                - points_3d_reconstructed[0, :].min(),
                points_3d_reconstructed[1, :].max()
                - points_3d_reconstructed[1, :].min(),
                points_3d_reconstructed[2, :].max()
                - points_3d_reconstructed[2, :].min(),
            ]
        ).max()
        / 2.0
    )
    mid_x_rec = (
        points_3d_reconstructed[0, :].max() + points_3d_reconstructed[0, :].min()
    ) * 0.5
    mid_y_rec = (
        points_3d_reconstructed[1, :].max() + points_3d_reconstructed[1, :].min()
    ) * 0.5
    mid_z_rec = (
        points_3d_reconstructed[2, :].max() + points_3d_reconstructed[2, :].min()
    ) * 0.5
    ax2.set_xlim(mid_x_rec - max_range_rec, mid_x_rec + max_range_rec)
    ax2.set_ylim(mid_y_rec - max_range_rec, mid_y_rec + max_range_rec)
    ax2.set_zlim(mid_z_rec - max_range_rec, mid_z_rec + max_range_rec)

    plt.tight_layout()
    plt.show()
    print("Visualization complete.")


# --- Main Execution ---
if __name__ == "__main__":
    # Parameters
    NUM_FRAMES = 15  # F >= 3 is generally required to resolve ambiguity
    NUM_POINTS = 100
    NOISE_LEVEL = 0.005  # Adjust noise level to see its effect
    RANK = 3
    SHAPE = "helix"  # Choose from: 'cube', 'sphere', 'pyramid', 'helix'

    # 1. Generate Data
    # In a real scenario, load your tracked 2D points here.
    # The shape should be (2 * NUM_FRAMES, NUM_POINTS)
    # points_2d_observed = load_your_data(...)
    points_3d_ground_truth, points_2d_observed, motion_ground_truth = (
        generate_synthetic_data(
            num_frames=NUM_FRAMES,
            num_points=NUM_POINTS,
            noise_level=NOISE_LEVEL,
            shape=SHAPE,
        )
    )

    # 2. Prepare Observation Matrix W
    W = prepare_observation_matrix(points_2d_observed, NUM_FRAMES)

    # 3. SVD and Rank Approximation
    U_k, Sigma_k, Vt_k = svd_and_rank_approx(W, rank=RANK)

    # 4. Factorization and Ambiguity Resolution
    M_reconstructed, S_reconstructed, Q_matrix, L_matrix = (
        factorize_and_resolve_ambiguity(U_k, Sigma_k, Vt_k, NUM_FRAMES)
    )
    # S_reconstructed contains the 3D points (shape: 3 x N)

    # 5. Visualize
    visualize_results(points_3d_ground_truth, S_reconstructed)

    print("\n--- Tomasi-Kanade SfM Process Finished ---")
    print(f"Reconstructed 3D points shape: {S_reconstructed.shape}")
    print(f"Reconstructed Motion matrix shape: {M_reconstructed.shape}")
    # Optional: Compare M_reconstructed with motion_ground_truth (up to global rotation/reflection)
