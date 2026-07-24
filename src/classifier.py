"""
End-to-End Classification Pipeline for Age Invariant Face Recognition.

Combines preprocessing, feature extraction, and MFDA into a unified
recognition pipeline supporting:
  - Training on a face aging dataset
  - Face identification (1:N matching)
  - Face verification (1:1 matching)
"""

import os
import sys
import numpy as np
import cv2
import joblib
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from src.preprocessing import FacePreprocessor
from src.feature_extraction import DenseFeatureExtractor
from src.mfda import MFDA


class AgeInvariantFaceRecognizer:
    """
    Complete age-invariant face recognition system.

    Implements the full pipeline from the paper:
      1. Face preprocessing (alignment, normalization)
      2. Dense SIFT + MLBP feature extraction (70 slices)
      3. MFDA classification (3,500 sub-classifiers)
    """

    def __init__(self, model_path=None):
        """
        Initialize the recognition system.

        Args:
            model_path: Path to a pre-trained model file (optional)
        """
        self.preprocessor = FacePreprocessor()
        self.feature_extractor = DenseFeatureExtractor()
        self.mfda = MFDA(n_slices=self.feature_extractor.num_slices)

        self.gallery_features = None
        self.gallery_labels = None
        self.gallery_paths = None
        self.gallery_ages = None

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)

    def preprocess_image(self, image_or_path, return_steps=False):
        """
        Preprocess a single image.

        Args:
            image_or_path: Image array or file path
            return_steps: Return intermediate visualization steps

        Returns:
            processed: 150x200 preprocessed face image
        """
        if isinstance(image_or_path, str):
            return self.preprocessor.preprocess_from_file(image_or_path, return_steps)
        else:
            return self.preprocessor.preprocess(image_or_path, return_steps)

    def extract_features(self, image):
        """
        Extract features from a preprocessed image.

        Args:
            image: Preprocessed 150x200 grayscale face image

        Returns:
            slices: List of 70 feature vectors
        """
        return self.feature_extractor.extract_features(image)

    def train(self, subjects_dict, use_preprocessed=False):
        """
        Train the MFDA model on a face aging dataset.

        Args:
            subjects_dict: dict mapping subject_id -> list of (image_path, age)
            use_preprocessed: If True, images are already preprocessed
        """
        print("\n" + "="*70)
        print("  TRAINING: Age Invariant Face Recognition System")
        print("="*70)

        # Step 1: Preprocess all images
        print("\n[Step 1/3] Preprocessing images...")
        all_images = []
        all_labels = []

        total = sum(len(v) for v in subjects_dict.values())
        pbar = tqdm(total=total, desc="Preprocessing")

        for sid, images in subjects_dict.items():
            for img_path, age in images:
                try:
                    if use_preprocessed:
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            continue
                        if img.shape != (config.IMAGE_HEIGHT, config.IMAGE_WIDTH):
                            img = cv2.resize(img, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
                    else:
                        img = self.preprocessor.preprocess_from_file(img_path)

                    all_images.append(img)
                    all_labels.append(sid)
                except Exception as e:
                    print(f"\n[WARN] Skipping {img_path}: {e}")
                pbar.update(1)

        pbar.close()
        print(f"[INFO] Preprocessed {len(all_images)} images from "
              f"{len(set(all_labels))} subjects")

        # Step 2: Extract features
        print("\n[Step 2/3] Extracting dense SIFT + MLBP features...")
        all_slices = self.feature_extractor.extract_features_batch(all_images)
        y = np.array(all_labels)

        # Step 3: Train MFDA
        print("\n[Step 3/3] Training MFDA classifiers...")
        self.mfda.train(all_slices, y)

        print("\n" + "="*70)
        print("  TRAINING COMPLETE")
        print("="*70)

    def build_gallery(self, subjects_dict, strategy='all', use_preprocessed=False):
        """
        Build the gallery (enrollment) set.

        Args:
            subjects_dict: dict mapping subject_id -> list of (image_path, age)
            strategy: 'all' (use all images) or 'youngest' (youngest image per subject)
            use_preprocessed: If True, images are already preprocessed
        """
        print("\n[INFO] Building gallery...")

        gallery_features = []
        gallery_labels = []
        gallery_paths = []
        gallery_ages = []

        for sid, images in tqdm(subjects_dict.items(), desc="Building gallery"):
            if strategy == 'youngest':
                sorted_imgs = sorted(images, key=lambda x: x[1])
                images_to_use = [sorted_imgs[0]]
            else:
                images_to_use = images

            for img_path, age in images_to_use:
                try:
                    if use_preprocessed:
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            continue
                        if img.shape != (config.IMAGE_HEIGHT, config.IMAGE_WIDTH):
                            img = cv2.resize(img, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
                    else:
                        img = self.preprocessor.preprocess_from_file(img_path)

                    features = self.feature_extractor.extract_features(img)
                    gallery_features.append(features)
                    gallery_labels.append(sid)
                    gallery_paths.append(img_path)
                    gallery_ages.append(age)
                except Exception as e:
                    print(f"\n[WARN] Skipping gallery image {img_path}: {e}")

        self.gallery_features = gallery_features
        self.gallery_labels = np.array(gallery_labels)
        self.gallery_paths = gallery_paths
        self.gallery_ages = np.array(gallery_ages)

        print(f"[INFO] Gallery: {len(gallery_features)} images, "
              f"{len(set(gallery_labels))} subjects")

    def identify(self, probe_image_or_path, top_k=5, use_preprocessed=False):
        """
        Identify a probe face against the gallery (1:N matching).

        Args:
            probe_image_or_path: Probe image or file path
            top_k: Number of top matches to return
            use_preprocessed: If True, image is already preprocessed

        Returns:
            results: list of (subject_id, score, gallery_path, gallery_age) tuples,
                     sorted by score (highest first)
        """
        # Preprocess and extract features
        if isinstance(probe_image_or_path, str):
            if use_preprocessed:
                img = cv2.imread(probe_image_or_path, cv2.IMREAD_GRAYSCALE)
                if img.shape != (config.IMAGE_HEIGHT, config.IMAGE_WIDTH):
                    img = cv2.resize(img, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
            else:
                img = self.preprocessor.preprocess_from_file(probe_image_or_path)
        else:
            if use_preprocessed:
                img = probe_image_or_path
            else:
                img = self.preprocessor.preprocess(probe_image_or_path)

        probe_features = self.feature_extractor.extract_features(img)

        # Use MFDA to get scores
        if self.mfda.is_trained:
            scores = self.mfda.predict_scores([probe_features])  # (1, N_classes)
            scores = scores[0]  # (N_classes,)

            # Map scores back to gallery entries
            results = []
            for i, (gal_label, gal_path, gal_age) in enumerate(
                    zip(self.gallery_labels, self.gallery_paths, self.gallery_ages)):
                # Find class index
                class_idx = np.where(self.mfda.class_labels == gal_label)[0]
                if len(class_idx) > 0:
                    score = scores[class_idx[0]]
                else:
                    score = -np.inf
                results.append((gal_label, score, gal_path, gal_age))

            # Sort by score (highest first) and return top-k unique subjects
            results.sort(key=lambda x: x[1], reverse=True)

            # Deduplicate by subject
            seen = set()
            unique_results = []
            for r in results:
                if r[0] not in seen:
                    seen.add(r[0])
                    unique_results.append(r)
                    if len(unique_results) >= top_k:
                        break

            return unique_results
        else:
            # Fallback: direct feature distance matching
            return self._direct_match(probe_features, top_k)

    def _direct_match(self, probe_features, top_k=5):
        """
        Direct feature matching without MFDA (fallback).

        Uses cosine similarity on concatenated feature vectors.
        """
        # Concatenate all slices
        probe_concat = np.concatenate(probe_features)

        results = []
        for i, gal_features in enumerate(self.gallery_features):
            gal_concat = np.concatenate(gal_features)

            # Cosine similarity
            sim = np.dot(probe_concat, gal_concat) / (
                np.linalg.norm(probe_concat) * np.linalg.norm(gal_concat) + 1e-10
            )
            results.append((
                self.gallery_labels[i], sim,
                self.gallery_paths[i], self.gallery_ages[i]
            ))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def verify(self, image1_or_path, image2_or_path, threshold=0.5):
        """
        Verify whether two face images belong to the same person (1:1 matching).

        Args:
            image1_or_path: First image or file path
            image2_or_path: Second image or file path
            threshold: Similarity threshold for verification

        Returns:
            is_same: Boolean indicating if same person
            similarity: Similarity score
        """
        # Preprocess both images
        if isinstance(image1_or_path, str):
            img1 = self.preprocessor.preprocess_from_file(image1_or_path)
        else:
            img1 = self.preprocessor.preprocess(image1_or_path)

        if isinstance(image2_or_path, str):
            img2 = self.preprocessor.preprocess_from_file(image2_or_path)
        else:
            img2 = self.preprocessor.preprocess(image2_or_path)

        # Extract features
        features1 = self.feature_extractor.extract_features(img1)
        features2 = self.feature_extractor.extract_features(img2)

        # Compute similarity across all slices
        total_similarity = 0.0
        for s in range(len(features1)):
            f1 = features1[s]
            f2 = features2[s]
            # Cosine similarity
            sim = np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-10)
            total_similarity += sim

        # Average similarity
        avg_similarity = total_similarity / len(features1)

        return avg_similarity >= threshold, avg_similarity

    def save_model(self, filepath=None):
        """Save the trained model."""
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, "mfda_model.pkl")

        model_data = {
            'mfda': self.mfda,
            'gallery_features': self.gallery_features,
            'gallery_labels': self.gallery_labels,
            'gallery_paths': self.gallery_paths,
            'gallery_ages': self.gallery_ages,
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model_data, filepath, compress=3)
        print(f"[INFO] Model saved to {filepath}")

    def load_model(self, filepath=None):
        """Load a trained model."""
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, "mfda_model.pkl")

        if not os.path.exists(filepath):
            print(f"[WARN] Model file not found: {filepath}")
            return

        model_data = joblib.load(filepath)
        self.mfda = model_data['mfda']
        self.gallery_features = model_data.get('gallery_features')
        self.gallery_labels = model_data.get('gallery_labels')
        self.gallery_paths = model_data.get('gallery_paths')
        self.gallery_ages = model_data.get('gallery_ages')
        print(f"[INFO] Model loaded from {filepath}")
