"""
Dense Local Feature Extraction for Age Invariant Face Recognition.

Implements the Densely Sampled Local Feature Description scheme from
Section II-A of the paper:

  1. SIFT descriptors: 128-dim per patch, densely sampled on a grid
     (no keypoint detection, just descriptor computation at each patch)

  2. Multi-scale LBP (MLBP): LBP computed at radii {1, 3, 5, 7},
     histograms concatenated → 236-dim per patch

  3. Patches: overlapping (50%) patches of size 16x16 and 32x32
     on a 150x200 normalized face image

  4. Slicing: Features are broken into slices (one per image row of patches)
     for the MFDA framework. Total: 70 slices.
"""

import numpy as np
import cv2
from skimage.feature import local_binary_pattern
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class DenseFeatureExtractor:
    """
    Extracts densely sampled SIFT and MLBP features from face images.

    As described in Table I and Section II-A of the paper:
      - Image size: 150x200
      - Patch sizes: 16x16 (408 patches) and 32x32 (88 patches)
      - Overlap: 50%
      - SIFT: 128 dim/patch
      - MLBP: 236 dim/patch (4 radii × 59 bins)
      - Total slices: 70 (across all 4 feature sets)
    """

    def __init__(self):
        self.image_width = config.IMAGE_WIDTH    # 150
        self.image_height = config.IMAGE_HEIGHT  # 200
        self.patch_sizes = config.PATCH_SIZES     # [16, 32]
        self.overlap_ratio = config.OVERLAP_RATIO # 0.5
        self.sift_dim = config.SIFT_DIM           # 128
        self.mlbp_radii = config.MLBP_RADII       # [1, 3, 5, 7]
        self.mlbp_points = config.MLBP_POINTS     # [8, 16, 24, 32]
        self.mlbp_bins = config.MLBP_BINS         # [59, 59, 59, 59]
        self.mlbp_dim = config.MLBP_DIM           # 236

        # Initialize SIFT descriptor
        self.sift = cv2.SIFT_create()

        # Pre-compute patch grid information for each patch size
        self.patch_info = {}
        for ps in self.patch_sizes:
            step = int(ps * (1 - self.overlap_ratio))
            n_h = (self.image_width - ps) // step + 1
            n_v = (self.image_height - ps) // step + 1
            self.patch_info[ps] = {
                'step': step,
                'n_horizontal': n_h,
                'n_vertical': n_v,
                'n_patches': n_h * n_v
            }

        # Compute slice information
        self._compute_slice_info()

    def _compute_slice_info(self):
        """
        Compute how features are organized into slices.

        From the paper (Table I):
          - 4 feature types: SIFT-16, SIFT-32, MLBP-16, MLBP-32
          - Each feature type contributes slices based on vertical patch count
          - SIFT-16: 24 rows of patches → but paper says total 70 slices

        Paper states 70 total slices. We compute:
          - SIFT with 16x16: n_v = 24 rows → 24 slices
          - SIFT with 32x32: n_v = 11 rows → 11 slices
          - MLBP with 16x16: n_v = 24 rows → 24 slices
          - MLBP with 32x32: n_v = 11 rows → 11 slices
          Total: 24 + 11 + 24 + 11 = 70 slices ✓
        """
        self.slice_info = []
        slice_idx = 0

        for ps in self.patch_sizes:
            info = self.patch_info[ps]
            n_h = info['n_horizontal']
            n_v = info['n_vertical']

            # SIFT slices for this patch size
            for row in range(n_v):
                self.slice_info.append({
                    'slice_idx': slice_idx,
                    'feature_type': 'sift',
                    'patch_size': ps,
                    'row': row,
                    'n_patches_in_row': n_h,
                    'dim_per_patch': self.sift_dim,
                    'total_dim': n_h * self.sift_dim
                })
                slice_idx += 1

        for ps in self.patch_sizes:
            info = self.patch_info[ps]
            n_h = info['n_horizontal']
            n_v = info['n_vertical']

            # MLBP slices for this patch size
            for row in range(n_v):
                self.slice_info.append({
                    'slice_idx': slice_idx,
                    'feature_type': 'mlbp',
                    'patch_size': ps,
                    'row': row,
                    'n_patches_in_row': n_h,
                    'dim_per_patch': self.mlbp_dim,
                    'total_dim': n_h * self.mlbp_dim
                })
                slice_idx += 1

        self.num_slices = len(self.slice_info)
        assert self.num_slices == 70, f"Expected 70 slices, got {self.num_slices}"

    def extract_sift_patch(self, patch):
        """
        Compute SIFT descriptor for a single image patch.

        Unlike standard SIFT, we do NOT extract keypoints.
        Instead, we compute the descriptor at the center of each patch
        (dense sampling as described in Section II-A).

        Args:
            patch: Grayscale image patch (ps x ps)

        Returns:
            descriptor: 128-dimensional SIFT feature vector
        """
        h, w = patch.shape[:2]

        # Create a keypoint at the center of the patch
        kp = cv2.KeyPoint(
            x=float(w / 2),
            y=float(h / 2),
            size=float(min(h, w))
        )

        # Compute SIFT descriptor
        _, desc = self.sift.compute(patch, [kp])

        if desc is not None and len(desc) > 0:
            return desc[0]  # 128-dim vector
        else:
            return np.zeros(self.sift_dim, dtype=np.float32)

    def extract_mlbp_patch(self, patch):
        """
        Compute Multi-scale LBP (MLBP) descriptor for a single patch.

        From Section II-A: MLBP computes LBP at four radii {1, 3, 5, 7}
        and concatenates the histograms → 236 dimensions.

        Uses uniform LBP (u2) patterns for rotation invariance.

        Args:
            patch: Grayscale image patch

        Returns:
            descriptor: 236-dimensional MLBP feature vector
        """
        patch_float = patch.astype(np.float64)
        descriptors = []

        for radius, n_points, n_bins in zip(self.mlbp_radii,
                                             self.mlbp_points,
                                             self.mlbp_bins):
            # Skip if patch is too small for the radius
            if patch.shape[0] < 2 * radius + 1 or patch.shape[1] < 2 * radius + 1:
                descriptors.append(np.zeros(n_bins, dtype=np.float32))
                continue

            # Compute LBP with uniform patterns
            lbp = local_binary_pattern(patch_float, n_points, radius, method='uniform')

            # Compute histogram (uniform patterns + 1 non-uniform bin)
            hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                                   range=(0, n_bins), density=True)
            descriptors.append(hist.astype(np.float32))

        return np.concatenate(descriptors)

    def extract_patches(self, image, patch_size):
        """
        Extract overlapping patches from the image on a regular grid.

        Args:
            image: Grayscale face image (200 x 150)
            patch_size: Size of square patches (16 or 32)

        Returns:
            patches: list of patches, organized row by row
            positions: list of (row, col, y, x) for each patch
        """
        info = self.patch_info[patch_size]
        step = info['step']
        n_h = info['n_horizontal']
        n_v = info['n_vertical']

        patches = []
        positions = []

        for row in range(n_v):
            for col in range(n_h):
                y = row * step
                x = col * step

                # Ensure we don't go out of bounds
                y_end = min(y + patch_size, image.shape[0])
                x_end = min(x + patch_size, image.shape[1])
                y = y_end - patch_size
                x = x_end - patch_size

                patch = image[y:y+patch_size, x:x+patch_size]
                patches.append(patch)
                positions.append((row, col, y, x))

        return patches, positions

    def extract_features(self, image):
        """
        Extract all features (SIFT + MLBP at both patch sizes) from a face image.

        Args:
            image: Preprocessed grayscale face image (200 x 150)

        Returns:
            slices: list of 70 feature vectors, one per slice
        """
        assert image.shape == (self.image_height, self.image_width), \
            f"Expected {self.image_height}x{self.image_width}, got {image.shape}"

        # Ensure uint8 for SIFT
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        slices = []
        slice_idx = 0

        # Extract SIFT features for each patch size
        for ps in self.patch_sizes:
            info = self.patch_info[ps]
            n_h = info['n_horizontal']
            n_v = info['n_vertical']

            patches, positions = self.extract_patches(image, ps)

            # Compute SIFT for all patches
            sift_features = []
            for patch in patches:
                desc = self.extract_sift_patch(patch)
                sift_features.append(desc)

            # Organize into slices (one per row)
            for row in range(n_v):
                row_features = []
                for col in range(n_h):
                    idx = row * n_h + col
                    row_features.append(sift_features[idx])
                slice_vec = np.concatenate(row_features)
                slices.append(slice_vec)
                slice_idx += 1

        # Extract MLBP features for each patch size
        for ps in self.patch_sizes:
            info = self.patch_info[ps]
            n_h = info['n_horizontal']
            n_v = info['n_vertical']

            patches, positions = self.extract_patches(image, ps)

            # Compute MLBP for all patches
            mlbp_features = []
            for patch in patches:
                desc = self.extract_mlbp_patch(patch)
                mlbp_features.append(desc)

            # Organize into slices (one per row)
            for row in range(n_v):
                row_features = []
                for col in range(n_h):
                    idx = row * n_h + col
                    row_features.append(mlbp_features[idx])
                slice_vec = np.concatenate(row_features)
                slices.append(slice_vec)
                slice_idx += 1

        assert len(slices) == self.num_slices, \
            f"Expected {self.num_slices} slices, got {len(slices)}"

        return slices

    def extract_features_batch(self, images):
        """
        Extract features for a batch of images.

        Args:
            images: list of preprocessed face images

        Returns:
            all_slices: list of list of slices per image
                        shape: [n_images][n_slices] each slice is a 1D array
        """
        from tqdm import tqdm

        all_slices = []
        for img in tqdm(images, desc="Extracting features"):
            slices = self.extract_features(img)
            all_slices.append(slices)

        return all_slices

    def get_slice_info(self):
        """Return information about all 70 slices."""
        return self.slice_info

    def visualize_patches(self, image, patch_size=32):
        """
        Visualize the patch grid on a face image for debugging.

        Args:
            image: Face image
            patch_size: Patch size to visualize

        Returns:
            vis: Visualization image with patch grid drawn
        """
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()

        info = self.patch_info[patch_size]
        step = info['step']
        n_h = info['n_horizontal']
        n_v = info['n_vertical']

        for row in range(n_v):
            for col in range(n_h):
                y = row * step
                x = col * step
                cv2.rectangle(vis, (x, y), (x + patch_size, y + patch_size),
                              (0, 255, 0), 1)

        return vis

    def visualize_lbp(self, image, radius=1, n_points=8):
        """
        Visualize LBP map for a face image.

        Args:
            image: Grayscale face image
            radius: LBP radius
            n_points: Number of LBP points

        Returns:
            lbp_map: LBP visualization (normalized to 0-255)
        """
        lbp = local_binary_pattern(image.astype(np.float64), n_points, radius, method='uniform')
        lbp_vis = ((lbp / lbp.max()) * 255).astype(np.uint8)
        return lbp_vis
