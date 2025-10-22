import numpy as np
import pandas as pd
import os

def embed_md_to_nd(points_md, target_dim):
    """
    Embed m-dimensional points in a higher-dimensional space by zero-padding.
    """
    n_points, m_dim = points_md.shape
    if target_dim < m_dim:
        raise ValueError("Target dimension must be >= input dimension.")
    points_nd = np.zeros((n_points, target_dim))
    points_nd[:, :m_dim] = points_md
    return points_nd

def rotation_matrix_nd(dim, i, j, theta):
    """
    Create a d-dimensional rotation matrix for rotation in the (i,j) plane.
    Indices i and j are zero-based.
    """
    R = np.eye(dim)
    c, s = np.cos(theta), np.sin(theta)
    R[i, i] = c
    R[i, j] = -s
    R[j, i] = s
    R[j, j] = c
    return R

def transform_points_nd(points_md, target_dim, rotations=[], translation_vector=None):
    """
    Embed m-dimensional points, apply arbitrary d-dimensional plane rotations and translation.
    """
    points_nd = embed_md_to_nd(points_md, target_dim)

    for (i, j, theta) in rotations:
        if i >= target_dim or j >= target_dim:
            raise ValueError(f"Rotation indices ({i},{j}) exceed target dimension {target_dim}.")
        R = rotation_matrix_nd(target_dim, i, j, theta)
        points_nd = points_nd @ R.T

    if translation_vector is not None:
        if len(translation_vector) != target_dim:
            raise ValueError(f"Translation vector length {len(translation_vector)} must match target dimension {target_dim}.")
        points_nd = points_nd + translation_vector

    return points_nd

def load_data(filename):
    df = pd.read_csv(filename)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return X, y

if __name__ == "__main__":

    data_dir = 'synthetic/spirals_augmented_norotations'

    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    n_spiral = 2

    X, y = load_data(f'synthetic/spirals/spirals_n{n_spiral}.csv')

    # Example: target dimension (max 7 for our predefined config)
    n_dim = 5   # Change this freely up to 7

    # Safe rotations that only use valid indices for any dim ≤ 7
    predefined_rotations = [
        (0, 1, np.radians(30)),   # xy
        (0, 2, np.radians(20)),   # xz
        (1, 2, np.radians(15)),   # yz
        (0, 3, np.radians(25)),   # xw
        (1, 3, np.radians(10)),   # yw
        (0, 4, np.radians(35)),   # xv
        (1, 4, np.radians(40)),   # yv
        (2, 3, np.radians(30)),   # zw
        (2, 4, np.radians(20)),   # zv
        (3, 4, np.radians(10)),   # wv
        (0, 5, np.radians(15)),   # xu
        (1, 5, np.radians(20)),   # yu
        (0, 6, np.radians(10)),   # xt
    ]

    # Filter rotations that fit the target dimension
    rotations = [(i, j, theta) for (i, j, theta) in predefined_rotations if i < n_dim and j < n_dim]

    # Example translation vector: non-zero for first 3, zeros for the rest
    translation_vector = np.zeros(n_dim)
    #translation_vector[:min(3, n_dim)] = [0.5, -1, 1.5][:min(3, n_dim)]

    # Apply transform
    transformed = transform_points_nd(
        X,
        target_dim=n_dim,
        rotations=rotations,
        translation_vector=translation_vector
    )

    # Save transformed data
    output_df = pd.DataFrame(transformed, columns=[f"x{i+1}" for i in range(n_dim)])
    output_df['y'] = y
    output_df.to_csv(os.path.join(data_dir, f'spirals_n{n_spiral}_{n_dim}.csv'), index=False)
