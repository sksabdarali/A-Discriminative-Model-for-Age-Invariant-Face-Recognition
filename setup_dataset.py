"""
Dataset Download and Setup Script.

Downloads and prepares face aging datasets for the project.
Supports: FG-NET (primary) and a synthetic fallback dataset.
"""

import os
import sys
import shutil
import zipfile
import urllib.request
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def create_synthetic_dataset(output_dir, n_subjects=30, images_per_subject=5):
    """
    Create a synthetic face aging dataset for testing.

    Uses OpenCV's face generation with controlled variations
    to simulate aging effects (wrinkles, contrast changes, etc.)

    This allows the system to be tested without requiring
    access to the FG-NET or MORPH databases.

    Args:
        output_dir: Directory to save synthetic images
        n_subjects: Number of synthetic subjects
        images_per_subject: Number of age variants per subject
    """
    print(f"\n[INFO] Creating synthetic dataset with {n_subjects} subjects, "
          f"{images_per_subject} images each...")

    os.makedirs(output_dir, exist_ok=True)

    # Try to use LFW subset or generate fully synthetic faces
    rng = np.random.RandomState(config.RANDOM_SEED)

    for subject_id in range(1, n_subjects + 1):
        # Generate a base face pattern (unique per subject)
        base_face = _generate_base_face(subject_id, rng)

        for age_idx in range(images_per_subject):
            # Simulate age = 10 + age_idx * 12 (e.g., 10, 22, 34, 46, 58)
            age = 10 + age_idx * 12

            # Apply aging transformations
            aged_face = _apply_aging_transform(base_face, age, rng)

            # Save with FG-NET naming convention: XXXAaa.jpg
            filename = f"{subject_id:03d}A{age:02d}.jpg"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, aged_face)

    total_images = n_subjects * images_per_subject
    print(f"[INFO] Created {total_images} synthetic images in {output_dir}")
    return output_dir


def _generate_base_face(subject_id, rng):
    """
    Generate a unique synthetic face for a subject.

    Creates a structured face image with:
      - Unique facial proportions (controlled by subject_id seed)
      - Eyes, nose, mouth regions
      - Skin texture
    """
    h, w = config.IMAGE_HEIGHT, config.IMAGE_WIDTH  # 200, 150

    # Start with a base skin tone
    skin_base = 180 + rng.randint(-30, 30)
    face = np.ones((h, w), dtype=np.uint8) * skin_base

    # Face oval
    center_x, center_y = w // 2, h // 2
    face_w = w // 2 - 5 + rng.randint(-5, 5)
    face_h = h // 2 - 10 + rng.randint(-5, 5)

    # Draw face shape
    cv2.ellipse(face, (center_x, center_y), (face_w, face_h), 0, 0, 360,
                skin_base, -1)

    # Add subtle texture (unique per subject)
    noise = rng.randint(-10, 10, size=(h, w)).astype(np.int16)
    face = np.clip(face.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Eyes
    eye_y = center_y - face_h // 3 + rng.randint(-3, 3)
    eye_spacing = face_w // 2 + rng.randint(-5, 5)
    left_eye_x = center_x - eye_spacing // 2
    right_eye_x = center_x + eye_spacing // 2
    eye_size = 8 + rng.randint(-2, 3)

    # Draw eyes (ellipses)
    cv2.ellipse(face, (left_eye_x, eye_y), (eye_size, eye_size // 2),
                0, 0, 360, 50, -1)
    cv2.ellipse(face, (right_eye_x, eye_y), (eye_size, eye_size // 2),
                0, 0, 360, 50, -1)

    # Eyebrows
    brow_y = eye_y - eye_size - 5
    brow_len = eye_size + 5
    cv2.line(face, (left_eye_x - brow_len//2, brow_y),
             (left_eye_x + brow_len//2, brow_y - 2), 80, 2)
    cv2.line(face, (right_eye_x - brow_len//2, brow_y - 2),
             (right_eye_x + brow_len//2, brow_y), 80, 2)

    # Nose
    nose_y = center_y + rng.randint(-5, 5)
    nose_w = 8 + rng.randint(-2, 3)
    nose_h = 15 + rng.randint(-3, 5)
    cv2.ellipse(face, (center_x, nose_y), (nose_w, nose_h), 0, 0, 360,
                skin_base - 20, 1)

    # Mouth
    mouth_y = center_y + face_h // 3 + rng.randint(-3, 5)
    mouth_w = 15 + rng.randint(-3, 5)
    cv2.ellipse(face, (center_x, mouth_y), (mouth_w, 5), 0, 0, 180,
                120, 2)

    # Gaussian blur for smoothness
    face = cv2.GaussianBlur(face, (3, 3), 0.8)

    return face


def _apply_aging_transform(base_face, age, rng):
    """
    Simulate aging effects on a face image.

    Applies:
      - Contrast reduction (aging skin loses contrast)
      - Subtle blurring (skin texture changes)
      - Noise increase (wrinkles/spots)
      - Brightness shifts
      - Minor geometric warping
    """
    face = base_face.copy().astype(np.float64)

    # Age factor (0 = young, 1 = old)
    age_factor = min(1.0, max(0.0, (age - 10) / 60.0))

    # 1. Contrast reduction with age
    mean_val = np.mean(face)
    contrast_scale = 1.0 - 0.3 * age_factor
    face = mean_val + contrast_scale * (face - mean_val)

    # 2. Add wrinkle-like texture noise
    wrinkle_intensity = age_factor * 15
    wrinkle_noise = rng.randn(*face.shape) * wrinkle_intensity
    face += wrinkle_noise

    # 3. Slight blurring (skin sagging effect)
    blur_kernel = max(1, int(1 + 2 * age_factor))
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    face = cv2.GaussianBlur(face, (blur_kernel, blur_kernel), 0.5 + age_factor)

    # 4. Brightness shift
    brightness_shift = rng.uniform(-10, 10) * age_factor
    face += brightness_shift

    # 5. Add some random age spots for older ages
    if age_factor > 0.5:
        n_spots = int(5 * (age_factor - 0.5) * 2)
        for _ in range(n_spots):
            spot_x = rng.randint(20, face.shape[1] - 20)
            spot_y = rng.randint(20, face.shape[0] - 20)
            spot_r = rng.randint(1, 3)
            spot_val = rng.uniform(-30, -10)
            cv2.circle(face, (spot_x, spot_y), spot_r,
                       np.mean(face) + spot_val, -1)

    # 6. Minor illumination variation
    face += rng.uniform(-5, 5)

    # Clip and convert
    face = np.clip(face, 0, 255).astype(np.uint8)

    return face


def download_fgnet(output_dir=None):
    """
    Provide instructions for downloading FG-NET database.

    FG-NET is freely available but requires manual download due to
    licensing. This function provides the download instructions.
    """
    if output_dir is None:
        output_dir = config.FGNET_DIR

    print("\n" + "="*70)
    print("  FG-NET AGING DATABASE DOWNLOAD")
    print("="*70)
    print("""
  The FG-NET Aging Database contains 1,002 face images from 82 subjects.
  It is freely available for research purposes.

  DOWNLOAD OPTIONS:
  
  1. Official source: http://www.fgnet.rsunit.com/
  
  2. Alternative mirrors:
     - https://yanweifu.github.io/FG_NET_data/
     - Search "FG-NET aging database download" online
  
  AFTER DOWNLOADING:
  
  Place all face images (001A01.JPG, 001A02.JPG, etc.) in:
""")
    print(f"    {output_dir}")
    print("""
  The filename format should be: XXXAaa[b].JPG
    - XXX: 3-digit subject ID (001-082)
    - A:   literal letter 'A'
    - aa:  2-digit age
    - b:   optional suffix
""")
    print("="*70)

    # Check if images already exist
    if os.path.exists(output_dir):
        images = [f for f in os.listdir(output_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        if images:
            print(f"\n  [OK] Found {len(images)} images in {output_dir}")
            return True

    print(f"\n  [INFO] No images found in {output_dir}")
    return False


def setup_dataset(use_synthetic=True, n_subjects=30, images_per_subject=5):
    """
    Setup the dataset for training and evaluation.

    First checks for FG-NET, falls back to synthetic data.

    Args:
        use_synthetic: If True, create synthetic data if FG-NET not found
        n_subjects: Number of synthetic subjects
        images_per_subject: Images per subject (for synthetic)

    Returns:
        dataset_path: Path to the dataset directory
        is_synthetic: Whether synthetic data was used
    """
    # Check for FG-NET
    fgnet_exists = False
    if os.path.exists(config.FGNET_DIR):
        images = [f for f in os.listdir(config.FGNET_DIR)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        if images:
            fgnet_exists = True
            print(f"[INFO] Found FG-NET database: {len(images)} images")
            return config.FGNET_DIR, False

    if not fgnet_exists:
        download_fgnet()

        if use_synthetic:
            print("\n[INFO] Creating synthetic dataset as FG-NET fallback...")
            synthetic_dir = os.path.join(config.DATA_DIR, "synthetic")
            create_synthetic_dataset(synthetic_dir, n_subjects, images_per_subject)
            return synthetic_dir, True
        else:
            raise FileNotFoundError(
                "FG-NET database not found. Place images in: " + config.FGNET_DIR
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dataset Setup")
    parser.add_argument('--synthetic', action='store_true',
                        help="Create synthetic dataset")
    parser.add_argument('--n-subjects', type=int, default=30,
                        help="Number of synthetic subjects")
    parser.add_argument('--images-per-subject', type=int, default=5,
                        help="Images per synthetic subject")
    parser.add_argument('--download-info', action='store_true',
                        help="Show FG-NET download info")

    args = parser.parse_args()

    if args.download_info:
        download_fgnet()
    elif args.synthetic:
        create_synthetic_dataset(
            os.path.join(config.DATA_DIR, "synthetic"),
            args.n_subjects,
            args.images_per_subject
        )
    else:
        setup_dataset()
