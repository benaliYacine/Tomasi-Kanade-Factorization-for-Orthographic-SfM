# Tomasi-Kanade Factorization for Structure from Motion

This repository contains an implementation of the Tomasi-Kanade factorization method for Structure from Motion (SfM). The algorithm reconstructs 3D structure from multiple orthographic views without the need for camera calibration.

## Overview

The Tomasi-Kanade factorization method is a classical computer vision technique used to recover 3D structure and camera motion from 2D point correspondences across multiple images. The method assumes orthographic projection and works by:

1. Tracking feature points across image sequences
2. Building an observation matrix of 2D coordinates
3. Performing SVD (Singular Value Decomposition) to extract 3D structure and motion
4. Resolving affine ambiguity to obtain a metric reconstruction

## Features

-   Feature detection and tracking across image sequences using SIFT
-   Automatic feature matching with ratio test filtering
-   Robust SVD-based factorization
-   Resolution of affine ambiguity to metric reconstruction
-   Comprehensive visualizations:
    -   SIFT features on images
    -   Feature matches between consecutive frames
    -   Point tracking visualization
    -   3D point cloud reconstruction
    -   3D surface reconstruction using Delaunay triangulation
    -   Multiple viewpoint renderings of the 3D model

## Installation

1. Clone this repository:

```
git clone <repository-url>
cd <repository-name>
```

2. Install the required dependencies:

```
pip install -r requirements.txt
```

## Usage

Place your image sequence in a directory (e.g., `images/door`) and run:

```python
python main.py
```

The script is configured to use the `images/door` directory by default. To use a different image set, modify the `IMAGE_FOLDER` variable in the main function.

### Configuration Options

You can adjust the following parameters in the main function:

-   `IMAGE_FOLDER`: Directory containing the input image sequence
-   `MAX_FEATURES_PER_IMAGE`: Maximum number of SIFT features to detect per image
-   `SIFT_RATIO_THRESHOLD`: Threshold for the SIFT ratio test (lower values = stricter matching)
-   `RANK`: Rank for the SVD approximation (usually 3 for 3D reconstruction)

## Results

The program generates the following output:

-   Visualizations for each step of the algorithm
-   3D point cloud of the reconstructed structure
-   3D surface reconstruction
-   Multiple viewpoint renderings
-   Detailed logs of the reconstruction process

All results are saved in the `results` directory, organized by the following structure:

-   `results/sift_features/`: Visualization of detected SIFT features
-   `results/feature_matches/`: Visualization of feature matches between frames
-   `results/tracks/`: Visualization of point tracks across frames
-   `results/matrices/`: Visualization and text files of matrices involved in the factorization
-   `results/3d_reconstruction/`: 3D point cloud and surface visualizations

## Theory

The Tomasi-Kanade factorization method is based on the following key steps:

1. **Tracking features**: Identifying and tracking a set of feature points across multiple frames
2. **Building the observation matrix W**: A 2F×P matrix (F frames, P points) containing the x and y coordinates of each tracked point
3. **Factorizing W**: Using SVD to decompose W into the product of a motion matrix M and a shape matrix S
4. **Resolving affine ambiguity**: Computing a transformation Q to convert from affine to metric reconstruction

The method assumes orthographic projection, and a scene with no occlusions where all points are visible in all frames.

## Requirements

-   Python 3.7 or higher
-   NumPy
-   Matplotlib
-   SciPy
-   OpenCV (with contrib modules for SIFT)
-   scikit-learn
