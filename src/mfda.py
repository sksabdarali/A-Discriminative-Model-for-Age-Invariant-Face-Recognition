"""
Multi-Feature Discriminant Analysis (MFDA) for Age Invariant Face Recognition.

Implements the core MFDA algorithm from Section II-B of the paper:

  The MFDA extends LDA by combining:
    1. Random Subspace Method — sample feature space to create diverse PCA subspaces
    2. Bagging — sample inter-class pairs near classification boundary for Sb
    3. Whitening — remove intra-personal variations via Sw whitening

  Training (for each of 70 slices):
    1. PCA with 300 dims (200 fixed + 100 random) → 10 random subspaces
    2. In each subspace: whiten Sw, find closest inter-class pairs
    3. Bagging: 5 different Sb matrices → 5 LDA classifiers per subspace
    4. Total: 10 × 5 = 50 classifiers per slice, 70 × 50 = 3,500 total

  Testing:
    1. Project probe through all classifiers
    2. Min-max normalize scores
    3. Score-sum fusion for final decision
"""

import numpy as np
from scipy import linalg
from sklearn.decomposition import PCA
import warnings
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class MFDAClassifier:
    """
    Multi-Feature Discriminant Analysis classifier.

    Each instance handles ONE slice of features.
    Multiple classifiers are constructed per slice using random subspace + bagging.
    """

    def __init__(self, slice_idx, n_subspaces=None, n_bagging=None,
                 pca_total_dim=None, pca_fixed_dim=None, pca_random_dim=None,
                 n_closest_pairs=None, n_sampled_pairs=None,
                 random_seed=None):
        """
        Initialize MFDA for a single slice.

        Args:
            slice_idx: Index of the feature slice (0-69)
            n_subspaces: Number of random PCA subspaces (default: 10)
            n_bagging: Number of bagging iterations per subspace (default: 5)
            pca_total_dim: Total PCA dimensions per subspace (default: 300)
            pca_fixed_dim: Fixed PCA dimensions (default: 200)
            pca_random_dim: Random PCA dimensions (default: 100)
            n_closest_pairs: Number of closest inter-class pairs to consider (default: 10000)
            n_sampled_pairs: Number of pairs to sample for each Sb (default: 2000)
            random_seed: Random seed for reproducibility
        """
        self.slice_idx = slice_idx
        self.n_subspaces = n_subspaces or config.NUM_RANDOM_SUBSPACES
        self.n_bagging = n_bagging or config.NUM_BAGGING_ITERATIONS
        self.pca_total_dim = pca_total_dim or config.PCA_TOTAL_DIM
        self.pca_fixed_dim = pca_fixed_dim or config.PCA_FIXED_DIM
        self.pca_random_dim = pca_random_dim or config.PCA_RANDOM_DIM
        self.n_closest_pairs = n_closest_pairs or config.NUM_CLOSEST_PAIRS
        self.n_sampled_pairs = n_sampled_pairs or config.NUM_SAMPLED_PAIRS
        self.random_seed = random_seed or config.RANDOM_SEED

        # Trained model components (populated during training)
        self.pca_model = None            # Full PCA model
        self.classifiers = []            # List of trained sub-classifiers
        self.num_classes = 0
        self.class_labels = None
        self.is_trained = False

    def _compute_scatter_matrices(self, X, y):
        """
        Compute within-class and between-class scatter matrices.

        From Equations (3) and (4) in the paper.

        Args:
            X: Feature matrix (N, D)
            y: Labels (N,)

        Returns:
            Sw: Within-class scatter matrix (D, D)
            Sb: Between-class scatter matrix (D, D)
            class_means: dict mapping label -> mean vector
            overall_mean: Overall mean vector
        """
        classes = np.unique(y)
        n_features = X.shape[1]

        overall_mean = np.mean(X, axis=0)
        Sw = np.zeros((n_features, n_features), dtype=np.float64)
        Sb = np.zeros((n_features, n_features), dtype=np.float64)
        class_means = {}

        for c in classes:
            X_c = X[y == c]
            n_c = X_c.shape[0]
            mean_c = np.mean(X_c, axis=0)
            class_means[c] = mean_c

            # Within-class scatter
            diff = X_c - mean_c
            Sw += diff.T @ diff

            # Between-class scatter
            mean_diff = (mean_c - overall_mean).reshape(-1, 1)
            Sb += n_c * (mean_diff @ mean_diff.T)

        return Sw, Sb, class_means, overall_mean

    def _whiten_within_class(self, Sw, regularization=1e-6):
        """
        Compute whitening transformation for within-class scatter.

        From Equation (6) in the paper:
          W = Λ^(-1/2) × Φ^T
        where Φ and Λ are eigenvectors and eigenvalues of Sw.

        Args:
            Sw: Within-class scatter matrix
            regularization: Small value added for numerical stability

        Returns:
            W: Whitening transformation matrix
        """
        # Add regularization for numerical stability
        Sw_reg = Sw + regularization * np.eye(Sw.shape[0])

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(Sw_reg)

        # Keep only positive eigenvalues
        pos_idx = eigenvalues > regularization
        eigenvalues = eigenvalues[pos_idx]
        eigenvectors = eigenvectors[:, pos_idx]

        # Whitening: W = Λ^(-1/2) × Φ^T
        W = np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T

        return W

    def _find_closest_inter_class_pairs(self, X, y, n_pairs):
        """
        Find the closest inter-class sample pairs.

        From Section II-B, Step 3: Select inter-class pairs with
        smallest distances (near the classification boundary).

        Args:
            X: Feature matrix (N, D) in whitened PCA space
            y: Labels (N,)
            n_pairs: Number of closest pairs to find

        Returns:
            pairs: list of (idx_i, idx_j, distance) tuples
        """
        classes = np.unique(y)
        n_samples = X.shape[0]

        # For efficiency, compute pairwise distances between class means first
        # then find individual sample pairs near boundaries
        pairs = []

        # For each pair of classes, find closest sample pairs
        for i, c1 in enumerate(classes):
            idx_c1 = np.where(y == c1)[0]
            X_c1 = X[idx_c1]

            for c2 in classes[i+1:]:
                idx_c2 = np.where(y == c2)[0]
                X_c2 = X[idx_c2]

                # Compute pairwise distances between samples of c1 and c2
                # Use efficient computation
                if len(idx_c1) * len(idx_c2) > 100000:
                    # Subsample for very large class pairs
                    sub1 = np.random.choice(len(idx_c1), min(100, len(idx_c1)), replace=False)
                    sub2 = np.random.choice(len(idx_c2), min(100, len(idx_c2)), replace=False)
                    X_sub1 = X_c1[sub1]
                    X_sub2 = X_c2[sub2]
                    idx_sub1 = idx_c1[sub1]
                    idx_sub2 = idx_c2[sub2]
                else:
                    X_sub1 = X_c1
                    X_sub2 = X_c2
                    idx_sub1 = idx_c1
                    idx_sub2 = idx_c2

                # Efficient distance computation
                sq1 = np.sum(X_sub1 ** 2, axis=1, keepdims=True)
                sq2 = np.sum(X_sub2 ** 2, axis=1, keepdims=True)
                dists = np.sqrt(np.maximum(sq1 + sq2.T - 2 * X_sub1 @ X_sub2.T, 0))

                # Find closest pairs
                for r in range(dists.shape[0]):
                    for c_idx in range(dists.shape[1]):
                        pairs.append((idx_sub1[r], idx_sub2[c_idx], dists[r, c_idx]))

        # Sort by distance and keep n_pairs closest
        pairs.sort(key=lambda x: x[2])
        return pairs[:n_pairs]

    def _build_between_class_scatter_from_pairs(self, X, pairs):
        """
        Construct between-class scatter matrix from selected inter-class pairs.

        From Equation (7) in the paper.

        Args:
            X: Feature matrix (N, D)
            pairs: list of (idx_i, idx_j, distance) tuples

        Returns:
            Sb: Between-class scatter matrix
        """
        n_features = X.shape[1]
        Sb = np.zeros((n_features, n_features), dtype=np.float64)

        for idx_i, idx_j, _ in pairs:
            diff = (X[idx_i] - X[idx_j]).reshape(-1, 1)
            Sb += diff @ diff.T

        Sb /= max(len(pairs), 1)
        return Sb

    def _build_lda_classifier(self, X_whitened, Sb, n_components=None):
        """
        Build an LDA classifier from whitened features and between-class scatter.

        Computes leading eigenvectors of Sb for projection.

        Args:
            X_whitened: Whitened feature matrix
            Sb: Between-class scatter matrix in whitened space
            n_components: Number of LDA dimensions (default: num_classes - 1)

        Returns:
            projection: LDA projection matrix (D, n_components)
        """
        if n_components is None:
            n_components = min(self.num_classes - 1, X_whitened.shape[1])

        n_components = max(1, min(n_components, Sb.shape[0]))

        try:
            eigenvalues, eigenvectors = np.linalg.eigh(Sb)
            # Sort in descending order
            sorted_idx = np.argsort(eigenvalues)[::-1]
            projection = eigenvectors[:, sorted_idx[:n_components]]
        except np.linalg.LinAlgError:
            # Fallback: use SVD
            U, s, Vt = np.linalg.svd(Sb)
            projection = U[:, :n_components]

        return projection.real

    def train(self, X_slice, y):
        """
        Train the MFDA classifier for this slice.

        Implements the full training procedure from Section II-B:
          1. PCA → 10 random subspaces (300 dims each)
          2. Whitening of Sw in each subspace
          3. Bagging → 5 Sb matrices per subspace → 5 LDA classifiers
          4. Total: 50 classifiers for this slice

        Args:
            X_slice: Feature matrix for this slice (N_samples, D_slice)
            y: Class labels (N_samples,)
        """
        rng = np.random.RandomState(self.random_seed + self.slice_idx)

        self.class_labels = np.unique(y)
        self.num_classes = len(self.class_labels)
        self.classifiers = []

        n_samples, n_features = X_slice.shape

        # Step 1: Full PCA
        # Keep all non-zero eigenvalue components
        max_pca_components = min(n_samples, n_features)
        self.pca_model = PCA(n_components=max_pca_components, random_state=self.random_seed)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_pca_full = self.pca_model.fit_transform(X_slice)

        n_pca_components = X_pca_full.shape[1]

        # Determine actual dimensions
        actual_fixed = min(self.pca_fixed_dim, n_pca_components)
        remaining = n_pca_components - actual_fixed
        actual_random = min(self.pca_random_dim, remaining)
        actual_total = actual_fixed + actual_random

        if actual_total < 2:
            # Too few features, use all available
            actual_total = n_pca_components
            actual_fixed = actual_total
            actual_random = 0

        # Step 2: Create random PCA subspaces
        for subspace_idx in range(self.n_subspaces):
            # Select dimensions: first `actual_fixed` are always included
            fixed_dims = list(range(actual_fixed))

            if actual_random > 0 and remaining > 0:
                random_dims = rng.choice(
                    range(actual_fixed, n_pca_components),
                    size=min(actual_random, remaining),
                    replace=False
                ).tolist()
            else:
                random_dims = []

            selected_dims = fixed_dims + random_dims
            X_subspace = X_pca_full[:, selected_dims]

            # Step 3: Compute and whiten within-class scatter
            Sw, _, class_means, overall_mean = self._compute_scatter_matrices(X_subspace, y)
            W = self._whiten_within_class(Sw)
            X_whitened = (X_subspace @ W.T) if W.shape[1] == X_subspace.shape[1] else X_subspace

            # Step 4: Find closest inter-class pairs in whitened space
            actual_n_closest = min(self.n_closest_pairs, 
                                   n_samples * (n_samples - 1) // 2)
            closest_pairs = self._find_closest_inter_class_pairs(
                X_whitened, y, actual_n_closest
            )

            # Step 5: Bagging — create multiple Sb matrices
            actual_n_sampled = min(self.n_sampled_pairs, len(closest_pairs))

            for bag_idx in range(self.n_bagging):
                if actual_n_sampled > 0 and len(closest_pairs) > 0:
                    # Randomly sample pairs
                    sampled_indices = rng.choice(
                        len(closest_pairs),
                        size=actual_n_sampled,
                        replace=len(closest_pairs) < actual_n_sampled
                    )
                    sampled_pairs = [closest_pairs[i] for i in sampled_indices]
                else:
                    sampled_pairs = closest_pairs

                # Build Sb from sampled pairs
                Sb = self._build_between_class_scatter_from_pairs(X_whitened, sampled_pairs)

                # Build LDA classifier
                projection = self._build_lda_classifier(X_whitened, Sb)

                # Compute class means in projected space for nearest-mean classification
                projected_class_means = {}
                for c in self.class_labels:
                    c_idx = np.where(y == c)[0]
                    X_c_whitened = X_whitened[c_idx]
                    X_c_projected = X_c_whitened @ projection
                    projected_class_means[c] = np.mean(X_c_projected, axis=0)

                # Store classifier components
                classifier = {
                    'selected_dims': selected_dims,
                    'whitening_matrix': W,
                    'lda_projection': projection,
                    'class_means': projected_class_means,
                    'subspace_idx': subspace_idx,
                    'bag_idx': bag_idx
                }
                self.classifiers.append(classifier)

        self.is_trained = True

    def predict_scores(self, X_slice):
        """
        Compute classification scores for test samples.

        For each classifier, project the test sample and compute
        distance to each class mean in the projected space.

        Args:
            X_slice: Feature matrix for this slice (N_test, D_slice)

        Returns:
            scores: (N_test, N_classes) score matrix
                    Higher score = more likely match
        """
        if not self.is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")

        n_test = X_slice.shape[0]
        n_classes = self.num_classes

        # Accumulate scores across all classifiers
        accumulated_scores = np.zeros((n_test, n_classes), dtype=np.float64)

        # PCA transform
        X_pca_full = self.pca_model.transform(X_slice)

        for clf in self.classifiers:
            # Select subspace dimensions
            X_subspace = X_pca_full[:, clf['selected_dims']]

            # Whiten
            W = clf['whitening_matrix']
            if W.shape[1] == X_subspace.shape[1]:
                X_whitened = X_subspace @ W.T
            else:
                X_whitened = X_subspace

            # Project
            projection = clf['lda_projection']
            X_projected = X_whitened @ projection

            # Compute similarity to class means (negative distance = similarity)
            class_means = clf['class_means']
            scores = np.zeros((n_test, n_classes), dtype=np.float64)

            for c_idx, c_label in enumerate(self.class_labels):
                if c_label in class_means:
                    mean_c = class_means[c_label]
                    dists = np.linalg.norm(X_projected - mean_c, axis=1)
                    scores[:, c_idx] = -dists  # Negative distance as similarity
                else:
                    scores[:, c_idx] = -np.inf

            # Min-max normalize this classifier's scores
            for i in range(n_test):
                s_min = scores[i].min()
                s_max = scores[i].max()
                if s_max - s_min > 1e-10:
                    scores[i] = (scores[i] - s_min) / (s_max - s_min)
                else:
                    scores[i] = 0

            accumulated_scores += scores

        return accumulated_scores


class MFDA:
    """
    Full Multi-Feature Discriminant Analysis framework.

    Manages all 70 slice classifiers and performs score-level fusion
    for final classification decision.
    """

    def __init__(self, n_slices=70, **kwargs):
        """
        Initialize the full MFDA framework.

        Args:
            n_slices: Number of feature slices (default: 70)
            **kwargs: Additional arguments passed to each MFDAClassifier
        """
        self.n_slices = n_slices
        self.kwargs = kwargs
        self.slice_classifiers = []
        self.is_trained = False
        self.class_labels = None

    def train(self, all_slices, y):
        """
        Train MFDA on all feature slices.

        Args:
            all_slices: List of N_samples, each containing n_slices feature vectors
                        i.e., all_slices[i][s] = feature vector for sample i, slice s
            y: Class labels (N_samples,)
        """
        from tqdm import tqdm

        self.class_labels = np.unique(y)
        n_samples = len(all_slices)
        self.slice_classifiers = []

        print(f"\n[MFDA] Training with {n_samples} samples, "
              f"{len(self.class_labels)} classes, {self.n_slices} slices")
        print(f"[MFDA] Each slice gets {config.CLASSIFIERS_PER_SLICE} classifiers")
        print(f"[MFDA] Total classifiers: {self.n_slices * config.CLASSIFIERS_PER_SLICE}")

        for s in tqdm(range(self.n_slices), desc="Training MFDA slices"):
            # Gather features for slice s from all samples
            X_slice = np.array([all_slices[i][s] for i in range(n_samples)])

            # Create and train classifier for this slice
            clf = MFDAClassifier(slice_idx=s, **self.kwargs)
            clf.train(X_slice, y)
            self.slice_classifiers.append(clf)

        self.is_trained = True
        print(f"[MFDA] Training complete. Total classifiers: "
              f"{sum(len(c.classifiers) for c in self.slice_classifiers)}")

    def predict_scores(self, all_slices):
        """
        Compute fused classification scores for test samples.

        Section II-B Testing Stage:
          1. Get scores from each slice's classifiers
          2. Min-max normalize each slice's scores
          3. Sum all scores (score-sum fusion)

        Args:
            all_slices: List of N_test samples, each containing n_slices feature vectors

        Returns:
            fused_scores: (N_test, N_classes) fused score matrix
        """
        if not self.is_trained:
            raise RuntimeError("MFDA not trained. Call train() first.")

        n_test = len(all_slices)
        n_classes = len(self.class_labels)
        fused_scores = np.zeros((n_test, n_classes), dtype=np.float64)

        for s in range(self.n_slices):
            # Gather features for slice s
            X_slice = np.array([all_slices[i][s] for i in range(n_test)])

            # Get scores from this slice
            scores = self.slice_classifiers[s].predict_scores(X_slice)

            # Min-max normalize across all test samples for this slice
            for c_idx in range(n_classes):
                col = scores[:, c_idx]
                s_min, s_max = col.min(), col.max()
                if s_max - s_min > 1e-10:
                    scores[:, c_idx] = (col - s_min) / (s_max - s_min)
                else:
                    scores[:, c_idx] = 0

            # Score-sum fusion
            fused_scores += scores

        return fused_scores

    def predict(self, all_slices):
        """
        Predict class labels for test samples.

        Args:
            all_slices: List of N_test samples

        Returns:
            predictions: (N_test,) predicted class labels
            scores: (N_test, N_classes) score matrix
        """
        scores = self.predict_scores(all_slices)
        pred_indices = np.argmax(scores, axis=1)
        predictions = self.class_labels[pred_indices]
        return predictions, scores

    def save(self, filepath):
        """Save trained MFDA model to disk."""
        import joblib
        model_data = {
            'n_slices': self.n_slices,
            'class_labels': self.class_labels,
            'slice_classifiers': self.slice_classifiers,
            'is_trained': self.is_trained
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model_data, filepath)
        print(f"[MFDA] Model saved to {filepath}")

    def load(self, filepath):
        """Load trained MFDA model from disk."""
        import joblib
        model_data = joblib.load(filepath)
        self.n_slices = model_data['n_slices']
        self.class_labels = model_data['class_labels']
        self.slice_classifiers = model_data['slice_classifiers']
        self.is_trained = model_data['is_trained']
        print(f"[MFDA] Model loaded from {filepath}")
        print(f"[MFDA] {len(self.class_labels)} classes, {self.n_slices} slices")
