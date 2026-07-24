"""
Utility functions for Age Invariant Face Recognition.

Provides helper functions for image I/O, dataset loading,
visualization, and score normalization.
"""

import os
import re
import numpy as np
import cv2
from collections import defaultdict
from tqdm import tqdm


def load_fgnet_dataset(dataset_path):
    """
    Load the FG-NET aging database.

    The FG-NET filename convention is: XXXAaa[b].JPG
      - XXX: 3-digit subject ID (001-082)
      - A:   literal 'A'
      - aa:  2-digit age
      - b:   optional suffix letter for multiple images at same age

    Args:
        dataset_path: Path to the FG-NET images directory.

    Returns:
        subjects: dict mapping subject_id -> list of (image_path, age)
    """
    subjects = defaultdict(list)
    pattern = re.compile(r'^(\d{3})A(\d{2})\w*\.(jpg|JPG|png|PNG|bmp)$', re.IGNORECASE)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_path}\n"
            f"Please download FG-NET and place images in this directory."
        )

    image_files = sorted(os.listdir(dataset_path))
    for fname in image_files:
        match = pattern.match(fname)
        if match:
            subject_id = int(match.group(1))
            age = int(match.group(2))
            img_path = os.path.join(dataset_path, fname)
            subjects[subject_id].append((img_path, age))

    if not subjects:
        # Try alternative naming: look for any image files and group by folder or prefix
        print(f"[WARN] No FG-NET style filenames found in {dataset_path}")
        print("[INFO] Attempting to load as generic image directory...")
        subjects = load_generic_dataset(dataset_path)

    print(f"[INFO] Loaded {sum(len(v) for v in subjects.values())} images "
          f"from {len(subjects)} subjects")
    return dict(subjects)


def load_generic_dataset(dataset_path):
    """
    Load a generic face dataset organized as:
      dataset_path/
        subject_001/
          img1.jpg
          img2.jpg
        subject_002/
          ...

    Returns:
        subjects: dict mapping subject_id -> list of (image_path, age)
    """
    subjects = defaultdict(list)
    subject_id = 0

    for entry in sorted(os.listdir(dataset_path)):
        entry_path = os.path.join(dataset_path, entry)
        if os.path.isdir(entry_path):
            subject_id += 1
            for img_file in sorted(os.listdir(entry_path)):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(entry_path, img_file)
                    # Extract age from filename if possible, otherwise use index
                    age = extract_age_from_filename(img_file)
                    subjects[subject_id].append((img_path, age))

    return dict(subjects)


def extract_age_from_filename(filename):
    """Try to extract age from filename. Returns 0 if not found."""
    # Try common patterns: age_XX, _XX_, (XX)
    patterns = [
        r'age[_]?(\d{1,3})',
        r'_(\d{1,3})_',
        r'\((\d{1,3})\)',
    ]
    for pat in patterns:
        match = re.search(pat, filename, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return 0


def load_image(image_path, grayscale=True):
    """
    Load an image from disk.

    Args:
        image_path: Path to the image file.
        grayscale: If True, convert to grayscale.

    Returns:
        image: numpy array (H, W) or (H, W, 3)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if grayscale:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    return img


def save_image(image, save_path):
    """Save an image to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, image)


def min_max_normalize(scores):
    """
    Min-max score normalization (as used in the paper, Section II-B).

    Normalizes scores to [0, 1] range.

    Args:
        scores: numpy array of shape (N,) or (N, M)

    Returns:
        Normalized scores in [0, 1]
    """
    s_min = np.min(scores)
    s_max = np.max(scores)

    if s_max - s_min < 1e-10:
        return np.zeros_like(scores)

    return (scores - s_min) / (s_max - s_min)


def compute_distance_matrix(gallery_features, probe_features, metric='cosine'):
    """
    Compute pairwise distance matrix between gallery and probe features.

    Args:
        gallery_features: (N_gallery, D) array
        probe_features: (N_probe, D) array
        metric: 'cosine' or 'euclidean'

    Returns:
        dist_matrix: (N_probe, N_gallery) distance matrix
    """
    if metric == 'cosine':
        # Normalize features
        gallery_norm = gallery_features / (np.linalg.norm(gallery_features, axis=1, keepdims=True) + 1e-10)
        probe_norm = probe_features / (np.linalg.norm(probe_features, axis=1, keepdims=True) + 1e-10)
        # Cosine distance = 1 - cosine similarity
        similarity = probe_norm @ gallery_norm.T
        dist_matrix = 1.0 - similarity
    elif metric == 'euclidean':
        # Efficient euclidean distance computation
        probe_sq = np.sum(probe_features ** 2, axis=1, keepdims=True)
        gallery_sq = np.sum(gallery_features ** 2, axis=1, keepdims=True)
        cross = probe_features @ gallery_features.T
        dist_matrix = np.sqrt(np.maximum(probe_sq + gallery_sq.T - 2 * cross, 0))
    else:
        raise ValueError(f"Unknown metric: {metric}")

    return dist_matrix


def create_gallery_probe_split(subjects, strategy='leave_one_out'):
    """
    Create gallery/probe splits for evaluation.

    For leave-one-out: each image serves as probe once,
    remaining images of the same subject form gallery.

    Args:
        subjects: dict mapping subject_id -> list of (image_path, age)
        strategy: 'leave_one_out' or 'youngest_oldest'

    Returns:
        splits: list of (probe_info, gallery_info) tuples
          where probe_info = (subject_id, image_path, age)
          and gallery_info = list of (subject_id, image_path, age)
    """
    splits = []

    if strategy == 'leave_one_out':
        # Each image serves as probe, all other images form gallery
        all_images = []
        for sid, images in subjects.items():
            for img_path, age in images:
                all_images.append((sid, img_path, age))

        for i, (probe_sid, probe_path, probe_age) in enumerate(all_images):
            gallery = []
            for j, (gal_sid, gal_path, gal_age) in enumerate(all_images):
                if i != j:
                    gallery.append((gal_sid, gal_path, gal_age))
            splits.append(((probe_sid, probe_path, probe_age), gallery))

    elif strategy == 'youngest_oldest':
        # Gallery: youngest image per subject; Probe: oldest image per subject
        gallery = []
        probes = []
        for sid, images in subjects.items():
            if len(images) < 2:
                continue
            sorted_imgs = sorted(images, key=lambda x: x[1])
            gallery.append((sid, sorted_imgs[0][0], sorted_imgs[0][1]))
            probes.append((sid, sorted_imgs[-1][0], sorted_imgs[-1][1]))

        for probe in probes:
            splits.append((probe, gallery))

    return splits


def display_results_table(results, title="Results"):
    """Print a formatted results table."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")
    print(f"{'='*60}\n")
