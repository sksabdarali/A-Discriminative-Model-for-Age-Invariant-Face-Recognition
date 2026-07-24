"""
Configuration file for Age Invariant Face Recognition.

All hyperparameters from the paper:
  "A Discriminative Model for Age Invariant Face Recognition"
  Zhifeng Li, Unsang Park, and Anil K. Jain
  IEEE TIFS, Vol. 6, No. 3, September 2011
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FGNET_DIR = os.path.join(DATA_DIR, "FGNET")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# Create directories
for d in [DATA_DIR, FGNET_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
IMAGE_WIDTH = 150          # Face image width after normalization
IMAGE_HEIGHT = 200         # Face image height after normalization
INTER_EYE_DISTANCE = 55    # Normalized inter-eye distance in pixels
EYE_Y_POSITION = 70        # Y-coordinate of eyes from top after alignment

# ──────────────────────────────────────────────
# Feature Extraction
# ──────────────────────────────────────────────
# Patch sizes (paper uses both 16x16 and 32x32)
PATCH_SIZES = [16, 32]

# Overlap ratio between adjacent patches (paper uses 50%)
OVERLAP_RATIO = 0.5

# SIFT descriptor dimensionality per patch
SIFT_DIM = 128

# MLBP radii (paper uses {1, 3, 5, 7})
MLBP_RADII = [1, 3, 5, 7]

# Number of LBP points per radius
MLBP_POINTS = [8, 16, 24, 32]  # Corresponding to radii

# MLBP histogram bins per radius
MLBP_BINS = [59, 59, 59, 59]   # Uniform LBP bins (58 uniform + 1 non-uniform)

# MLBP total dimensions per patch
MLBP_DIM = sum(MLBP_BINS)  # 236

# ──────────────────────────────────────────────
# MFDA Parameters
# ──────────────────────────────────────────────
# PCA dimensions in each random subspace
PCA_TOTAL_DIM = 300
PCA_FIXED_DIM = 200         # First 200 eigenvectors (largest eigenvalues)
PCA_RANDOM_DIM = 100        # 100 randomly selected from remaining

# Number of random PCA subspaces per slice
NUM_RANDOM_SUBSPACES = 10

# Number of between-class scatter matrices per subspace (bagging)
NUM_BAGGING_ITERATIONS = 5

# Inter-class pair selection
NUM_CLOSEST_PAIRS = 10000   # Select 10,000 closest inter-class pairs
NUM_SAMPLED_PAIRS = 2000    # Randomly sample 2,000 from the 10,000

# Total classifiers per slice = NUM_RANDOM_SUBSPACES * NUM_BAGGING_ITERATIONS
CLASSIFIERS_PER_SLICE = NUM_RANDOM_SUBSPACES * NUM_BAGGING_ITERATIONS  # 50

# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────
MAX_RANK = 50               # Maximum rank for CMC curve

# ──────────────────────────────────────────────
# Demo
# ──────────────────────────────────────────────
STREAMLIT_PAGE_TITLE = "Age Invariant Face Recognition"
STREAMLIT_PAGE_ICON = "🔍"
