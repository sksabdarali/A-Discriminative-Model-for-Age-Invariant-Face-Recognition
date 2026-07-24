"""
Face Preprocessing Module for Age Invariant Face Recognition.

Implements the preprocessing pipeline described in Section III-A of the paper:
  1. Face detection
  2. Eye landmark detection
  3. Rotation alignment (eyes horizontal)
  4. Scale normalization (fixed inter-eye distance)
  5. Tight cropping (remove background/hair)
  6. Resize to 150x200 pixels
  7. Histogram equalization (photometric normalization)

Uses dlib for robust face/eye detection, with OpenCV Haar cascade as fallback.
"""

import os
import numpy as np
import cv2

try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("[WARN] dlib not available. Using OpenCV cascade fallback for face detection.")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FacePreprocessor:
    """
    Face preprocessing pipeline as described in the paper.

    Handles face detection, alignment, normalization, and cropping
    to produce standardized 150x200 face images.
    """

    def __init__(self):
        """Initialize face/landmark detectors."""
        self.target_width = config.IMAGE_WIDTH      # 150
        self.target_height = config.IMAGE_HEIGHT     # 200
        self.inter_eye_dist = config.INTER_EYE_DISTANCE  # 55
        self.eye_y_pos = config.EYE_Y_POSITION      # 70

        # Initialize dlib detectors
        if DLIB_AVAILABLE:
            self.face_detector = dlib.get_frontal_face_detector()
            # Download shape predictor if not present
            predictor_path = os.path.join(config.BASE_DIR, "data",
                                          "shape_predictor_68_face_landmarks.dat")
            if os.path.exists(predictor_path):
                self.landmark_predictor = dlib.shape_predictor(predictor_path)
            else:
                self.landmark_predictor = None
                print(f"[WARN] Landmark predictor not found at {predictor_path}")
                print("[INFO] Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        else:
            self.face_detector = None
            self.landmark_predictor = None

        # OpenCV cascade fallback
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    def detect_face(self, image):
        """
        Detect the largest face in the image.

        Args:
            image: Grayscale image (H, W)

        Returns:
            (x, y, w, h): Face bounding box, or None if not detected
        """
        if DLIB_AVAILABLE and self.face_detector is not None:
            faces = self.face_detector(image, 1)
            if len(faces) > 0:
                # Return the largest face
                largest = max(faces, key=lambda r: r.width() * r.height())
                return (largest.left(), largest.top(),
                        largest.width(), largest.height())

        # Fallback to OpenCV
        faces = self.face_cascade.detectMultiScale(
            image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) > 0:
            # Return the largest face
            largest_idx = np.argmax(faces[:, 2] * faces[:, 3])
            return tuple(faces[largest_idx])

        return None

    def detect_eyes(self, image, face_bbox=None):
        """
        Detect eye positions in the image.

        Args:
            image: Grayscale image (H, W)
            face_bbox: Optional (x, y, w, h) face region to search within

        Returns:
            (left_eye, right_eye): Tuples of (x, y) eye center coordinates,
                                   or (None, None) if detection fails
        """
        if face_bbox is not None:
            x, y, w, h = face_bbox
            face_img = image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            face_img = image
            offset_x, offset_y = 0, 0

        # Try dlib landmark detection first
        if DLIB_AVAILABLE and self.landmark_predictor is not None:
            if face_bbox is not None:
                rect = dlib.rectangle(x, y, x+w, y+h)
            else:
                faces = self.face_detector(image, 1)
                if len(faces) == 0:
                    return None, None
                rect = faces[0]

            landmarks = self.landmark_predictor(image, rect)

            # Left eye: landmarks 36-41, Right eye: landmarks 42-47
            left_eye_pts = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)]
            right_eye_pts = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)]

            left_eye = np.mean(left_eye_pts, axis=0).astype(int)
            right_eye = np.mean(right_eye_pts, axis=0).astype(int)

            return tuple(left_eye), tuple(right_eye)

        # Fallback: OpenCV eye cascade
        eyes = self.eye_cascade.detectMultiScale(
            face_img, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15)
        )

        if len(eyes) >= 2:
            # Sort by y-coordinate (top eyes first), then by x
            eyes = sorted(eyes, key=lambda e: e[1])
            # Take the top two detections
            top_eyes = sorted(eyes[:2], key=lambda e: e[0])

            left_eye = (top_eyes[0][0] + top_eyes[0][2] // 2 + offset_x,
                        top_eyes[0][1] + top_eyes[0][3] // 2 + offset_y)
            right_eye = (top_eyes[1][0] + top_eyes[1][2] // 2 + offset_x,
                         top_eyes[1][1] + top_eyes[1][3] // 2 + offset_y)

            return left_eye, right_eye

        return None, None

    def align_face(self, image, left_eye, right_eye):
        """
        Align face by rotating so eyes are horizontal and scaling
        to fixed inter-eye distance.

        Paper Section III-A steps 1-3:
          (1) Rotate face to align with vertical orientation
          (2) Scale so inter-eye distance is consistent
          (3) Crop tightly

        Args:
            image: Input image (grayscale or color)
            left_eye: (x, y) of left eye center
            right_eye: (x, y) of right eye center

        Returns:
            aligned: Aligned and cropped face image (target_height x target_width)
        """
        # Calculate angle between eyes
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        angle = np.degrees(np.arctan2(dy, dx))

        # Calculate current inter-eye distance
        current_dist = np.sqrt(dx**2 + dy**2)
        if current_dist < 1:
            current_dist = 1

        # Scale factor to achieve target inter-eye distance
        scale = self.inter_eye_dist / current_dist

        # Center of eyes (rotation center)
        eye_center = ((left_eye[0] + right_eye[0]) / 2.0,
                      (left_eye[1] + right_eye[1]) / 2.0)

        # Rotation matrix with scaling
        M = cv2.getRotationMatrix2D(eye_center, angle, scale)

        # Adjust translation so eyes are at desired position
        # After rotation, eyes center should be at (target_width/2, eye_y_pos)
        M[0, 2] += self.target_width / 2.0 - eye_center[0]
        M[1, 2] += self.eye_y_pos - eye_center[1]

        # Apply affine transformation
        aligned = cv2.warpAffine(
            image, M,
            (self.target_width, self.target_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        return aligned

    def histogram_equalize(self, image):
        """
        Apply histogram equalization for photometric normalization.
        Paper Section III-A step (4).

        Args:
            image: Grayscale face image

        Returns:
            equalized: Histogram-equalized image
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # for better local contrast normalization
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        equalized = clahe.apply(image)

        return equalized

    def preprocess(self, image, return_steps=False):
        """
        Full preprocessing pipeline.

        Steps (as per paper Section III-A):
          1. Face detection
          2. Eye detection
          3. Rotation alignment
          4. Scale normalization
          5. Tight cropping
          6. Resize to 150x200
          7. Histogram equalization

        Args:
            image: Input image (can be color or grayscale)
            return_steps: If True, return intermediate results for visualization

        Returns:
            processed: Preprocessed face image (150x200 grayscale)
            steps: dict of intermediate images (only if return_steps=True)
        """
        steps = {}

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if return_steps:
            steps['original'] = image.copy()

        # Step 1: Detect face
        face_bbox = self.detect_face(gray)

        if face_bbox is None:
            # If no face detected, use the entire image
            face_bbox = (0, 0, gray.shape[1], gray.shape[0])

        if return_steps:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            x, y, w, h = face_bbox
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)
            steps['face_detection'] = vis

        # Step 2: Detect eyes
        left_eye, right_eye = self.detect_eyes(gray, face_bbox)

        if left_eye is None or right_eye is None:
            # Fallback: estimate eye positions from face bounding box
            x, y, w, h = face_bbox
            left_eye = (x + int(w * 0.3), y + int(h * 0.35))
            right_eye = (x + int(w * 0.7), y + int(h * 0.35))

        if return_steps:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.circle(vis, left_eye, 5, (0, 255, 0), -1)
            cv2.circle(vis, right_eye, 5, (0, 0, 255), -1)
            steps['eye_detection'] = vis

        # Steps 3-5: Align, scale, crop
        aligned = self.align_face(gray, left_eye, right_eye)

        if return_steps:
            steps['aligned'] = aligned.copy()

        # Step 6: Ensure correct size (already done in align_face)
        assert aligned.shape == (self.target_height, self.target_width), \
            f"Unexpected shape: {aligned.shape}"

        # Step 7: Histogram equalization
        equalized = self.histogram_equalize(aligned)

        if return_steps:
            steps['equalized'] = equalized.copy()

        if return_steps:
            return equalized, steps
        return equalized

    def preprocess_from_file(self, image_path, return_steps=False):
        """
        Load and preprocess a face image from file.

        Args:
            image_path: Path to the image file
            return_steps: If True, return intermediate results

        Returns:
            processed: Preprocessed face image (150x200 grayscale)
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        return self.preprocess(image, return_steps=return_steps)


def preprocess_dataset(dataset_path, output_path, subjects_dict=None):
    """
    Preprocess all images in a dataset.

    Args:
        dataset_path: Path to the raw dataset
        output_path: Path to save preprocessed images
        subjects_dict: Optional pre-loaded subjects dict

    Returns:
        preprocessed_subjects: dict mapping subject_id -> list of (preprocessed_path, age)
    """
    from src.utils import load_fgnet_dataset

    preprocessor = FacePreprocessor()
    os.makedirs(output_path, exist_ok=True)

    if subjects_dict is None:
        subjects_dict = load_fgnet_dataset(dataset_path)

    preprocessed_subjects = {}
    total = sum(len(v) for v in subjects_dict.values())

    print(f"[INFO] Preprocessing {total} images...")
    from tqdm import tqdm

    pbar = tqdm(total=total, desc="Preprocessing")
    for sid, images in subjects_dict.items():
        preprocessed_subjects[sid] = []
        for img_path, age in images:
            try:
                processed = preprocessor.preprocess_from_file(img_path)

                # Save preprocessed image
                fname = os.path.basename(img_path)
                save_path = os.path.join(output_path, fname)
                cv2.imwrite(save_path, processed)

                preprocessed_subjects[sid].append((save_path, age))
            except Exception as e:
                print(f"\n[WARN] Failed to preprocess {img_path}: {e}")

            pbar.update(1)

    pbar.close()
    print(f"[INFO] Successfully preprocessed "
          f"{sum(len(v) for v in preprocessed_subjects.values())} images")

    return preprocessed_subjects
