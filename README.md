# A Discriminative Model for Age-Invariant Face Recognition

Implementation of the research paper:
**"A Discriminative Model for Age Invariant Face Recognition"**
by Zhifeng Li, Unsang Park, and Anil K. Jain — *IEEE Transactions on Information Forensics and Security (TIFS), Vol. 6, No. 3, September 2011*

---

## 📌 About the Project

Face recognition systems often fail when the person's appearance has changed over time due to aging. This project tackles that challenge by implementing a **Multi-Feature Discriminant Analysis (MFDA)** framework that can recognize individuals across different ages — from childhood photos to adulthood.

The system extracts **age-robust facial features** using dense local descriptors (SIFT and Multi-scale LBP) and then applies a discriminative learning approach that separates identity information from age-related variations. It is evaluated using the **FG-NET Aging Dataset** and includes an interactive **Streamlit web demo** for real-time face matching.

---

## 🏗️ System Architecture

```
Input Image
    │
    ├──▶ Face Detection (dlib / OpenCV Haar Cascade)
    ├──▶ Eye Landmark Detection & Alignment
    ├──▶ Scale Normalization (55px inter-eye distance)
    ├──▶ Histogram Equalization (CLAHE)
    │       ↓
    │   150×200 Grayscale Face
    │       ↓
    ├──▶ Dense SIFT (16×16 + 32×32 patches, 50% overlap)
    ├──▶ Dense MLBP (16×16 + 32×32 patches, 50% overlap)
    │       ↓
    │   70 Feature Slices
    │       ↓
    ├──▶ MFDA: 10 Random PCA Subspaces × 5 Bagged LDA per slice
    │       ↓
    │   3,500 Sub-classifiers
    │       ↓
    ├──▶ Min-Max Score Normalization
    ├──▶ Score-Sum Fusion
    │       ↓
    └──▶ Final Recognition Decision
```

---

## 📂 Project Structure

```
├── config.py                  # All hyperparameters and paths
├── train.py                   # Training entry point
├── test.py                    # Evaluation with leave-one-out protocol
├── demo.py                    # Streamlit interactive web demo
├── setup_dataset.py           # Dataset download and synthetic data generation
├── requirements.txt           # Python dependencies
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Face detection, alignment, normalization
│   ├── feature_extraction.py  # Dense SIFT + Multi-scale LBP extraction
│   ├── mfda.py                # Core MFDA algorithm (Random Subspace + Bagging + LDA)
│   ├── classifier.py          # High-level recognizer wrapper
│   ├── evaluation.py          # CMC curves, leave-one-out evaluation
│   └── utils.py               # Dataset loading, visualization helpers
│
├── data/
│   └── synthetic/             # Synthetic face images for testing (80 images, 20 subjects)
│
└── results/
    └── plots/                 # CMC curves and evaluation outputs
```

---

## 🔬 How It Is Coded

### 1. Face Preprocessing (`src/preprocessing.py`)

The preprocessing pipeline normalizes raw face images to remove pose, scale, and illumination variations:

- **Face Detection**: Uses `dlib`'s frontal face detector as the primary method, with OpenCV's Haar cascade as a fallback.
- **Eye Landmark Detection**: Detects the 68 facial landmarks using dlib's shape predictor (landmarks 36–47 for eyes). Falls back to OpenCV's eye cascade detector.
- **Geometric Alignment**: Computes the angle between the two eyes and applies an affine transformation to rotate the face so that both eyes are on a horizontal line.
- **Scale Normalization**: Scales the image so that the inter-eye distance is exactly **55 pixels**, with eyes positioned at **y = 70** from the top.
- **Histogram Equalization**: Applies **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to handle lighting differences across photos taken years apart.
- **Output**: A standardized **150×200** grayscale face image.

### 2. Feature Extraction (`src/feature_extraction.py`)

Dense local features capture facial texture at multiple scales, making them robust to aging effects:

- **Dense SIFT**: Instead of detecting keypoints, SIFT descriptors (128-dim) are computed at the **center of every patch** on a regular grid. This is done at two scales: **16×16** and **32×32** patches with **50% overlap**.
- **Multi-scale LBP (MLBP)**: Local Binary Patterns are computed at four radii — **{1, 3, 5, 7}** — and their uniform-pattern histograms are concatenated into a **236-dim** descriptor per patch.
- **Feature Slicing**: Features are organized into **70 slices** (one per row of patches across all feature types):
  - SIFT with 16×16 patches → 24 slices
  - SIFT with 32×32 patches → 11 slices
  - MLBP with 16×16 patches → 24 slices
  - MLBP with 32×32 patches → 11 slices

### 3. Multi-Feature Discriminant Analysis — MFDA (`src/mfda.py`)

MFDA is the core algorithm that learns a discriminative subspace separating identity from age:

- **Random Subspace Method**: For each slice, PCA is performed to reduce dimensionality. Then **10 random subspaces** are created — each uses the top 200 eigenvectors plus 100 randomly selected remaining ones (300 total dimensions).
- **Within-Class Scatter Whitening**: The within-class scatter matrix (Sw) is whitened using eigendecomposition: `W = Λ^(-1/2) × Φ^T`. This removes intra-personal (age-related) variations.
- **Boundary-Focused Pair Selection**: The algorithm finds the **10,000 closest inter-class sample pairs** in the whitened space — these are the hardest-to-distinguish pairs near the classification boundary.
- **Bagging**: From the closest pairs, **5 different random samples** of 2,000 pairs each are drawn to construct 5 different between-class scatter matrices (Sb), yielding 5 LDA classifiers per subspace.
- **Total**: 70 slices × 10 subspaces × 5 bagged classifiers = **3,500 sub-classifiers**.
- **Score Fusion**: At test time, each sub-classifier outputs a distance-based similarity score. Scores are **min-max normalized** and then summed across all 3,500 classifiers for the final decision.

### 4. Training & Evaluation (`train.py`, `test.py`)

- **Training**: Loads dataset → preprocesses all images → extracts 70 feature slices per image → trains the MFDA model → saves as `.pkl`.
- **Evaluation**: Uses **leave-one-out protocol** — each image is tested against all others. Generates **CMC (Cumulative Match Characteristic)** curves showing rank-N recognition accuracy.
- **Baseline Comparison**: Optionally compares MFDA against standard LDA (Fisherface) on both raw pixels and SIFT+MLBP features using the `--compare-lda` flag.

### 5. Interactive Demo (`demo.py`)

A **Streamlit web application** with four tabs:
1. **Preprocessing** — Upload a face image and visualize each preprocessing step.
2. **Feature Extraction** — See the patch grids, LBP maps, and feature statistics.
3. **Face Matching** — Upload two face images to check if they belong to the same person.
4. **Evaluation** — View CMC curves and evaluation reports.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/sksabdarali/A-Discriminative-Model-for-Age-Invariant-Face-Recognition.git
cd A-Discriminative-Model-for-Age-Invariant-Face-Recognition

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Train with synthetic data (default)
python train.py

# Train with reduced parameters (faster, for quick testing)
python train.py --reduced

# Train with custom subject count
python train.py --n-subjects 50 --images-per-subject 8
```

### Evaluation

```bash
# Run leave-one-out evaluation
python test.py

# Compare MFDA with standard LDA baselines
python test.py --compare-lda
```

### Interactive Demo

```bash
streamlit run demo.py
```

---

## ⚠️ Difficulties Faced and How We Solved Them

### 1. Handling High-Dimensional Feature Spaces

**Problem**: Each face image produces 70 feature slices with thousands of dimensions each (e.g., 17 patches × 128 SIFT dims = 2,176 per slice for 16×16 patches). Training LDA directly on such high-dimensional data with a small number of samples leads to **singular scatter matrices** — a classic "curse of dimensionality" problem.

**Solution**: We adopted the paper's **Random Subspace Method**. PCA first reduces the dimensionality to 300, using a mix of the top 200 eigenvectors (preserving the most variance) and 100 randomly selected ones (adding diversity). This prevents singular matrices while preserving discriminative information. Additionally, we add a small **regularization term** (`1e-6 × I`) to the within-class scatter matrix before inversion to ensure numerical stability.

---

### 2. Dealing with Small Training Set (Few Samples Per Subject)

**Problem**: The FG-NET dataset contains only **6–18 images per subject** across different ages. Standard discriminant analysis needs many samples to estimate scatter matrices reliably. With so few samples, the between-class scatter matrix (Sb) can be poorly estimated, leading to weak classifiers.

**Solution**: We implemented **bagging on inter-class pairs**. Instead of using all inter-class comparisons (which would be dominated by easy, far-apart pairs), we:
1. Find the **10,000 closest inter-class pairs** — these lie near the classification boundary and are most informative.
2. **Randomly sample 2,000 pairs** from them to build each Sb matrix.
3. Repeat this 5 times per subspace, creating **diverse classifiers** that collectively cover the boundary better than any single classifier.

---

### 3. Face Detection and Alignment Failures

**Problem**: Photos spanning decades have vastly different quality — old scanned photos from the 1970s vs. modern digital photos. Face detection often **failed on low-resolution or noisy old photographs**, and eye detection was unreliable on small faces, breaking the alignment pipeline.

**Solution**: We built a **multi-fallback detection pipeline**:
- **Primary**: dlib's HOG-based frontal face detector + 68-landmark shape predictor for precise eye localization.
- **Fallback 1**: OpenCV's Haar cascade for face detection + eye cascade for eye positions.
- **Fallback 2**: If no face is detected at all, use the full image. If eyes can't be found, estimate their positions at 30% and 70% of the face width, at 35% of the face height.

This ensures every image gets processed, even if alignment is approximate for difficult cases.

---

### 4. Computational Cost of 3,500 Classifiers

**Problem**: Training 3,500 individual LDA classifiers (70 slices × 10 subspaces × 5 bagging iterations) is **computationally expensive**. Each classifier requires PCA, whitening, pairwise distance computation, and eigendecomposition. Naively computing all pairwise distances between samples of different classes is O(N²).

**Solution**: We implemented several optimizations:
- **Efficient distance computation**: Used vectorized NumPy operations (`sq1 + sq2.T - 2 * X @ X.T`) instead of nested loops for pairwise distances.
- **Subsampling for large class pairs**: When the number of pairwise comparisons exceeds 100,000, we subsample 100 samples from each class before computing distances.
- **Reduced mode**: Added a `--reduced` flag to `train.py` that uses only 3 subspaces and 2 bagging iterations (6 classifiers per slice instead of 50) for quick experimentation.
- **Progress tracking**: Used `tqdm` progress bars throughout training to monitor progress across all 70 slices.

---

### 5. Score Normalization Across Diverse Classifiers

**Problem**: The 3,500 sub-classifiers operate in different feature spaces and produce scores on vastly different scales. Simply summing raw scores causes classifiers with larger magnitudes to dominate, while classifiers with smaller (but potentially more discriminative) scores get drowned out.

**Solution**: We applied **two-level min-max normalization** as described in the paper:
1. **Per-classifier normalization**: After each sub-classifier computes distance-based scores, they are normalized to [0, 1] across all classes for that test sample.
2. **Per-slice normalization**: After accumulating scores from all classifiers within a slice, scores are normalized again across all test samples.

This ensures every classifier contributes equally to the final fused score, regardless of its native score range.

---

### 6. dlib Installation Issues on Windows

**Problem**: `dlib` requires CMake and a C++ compiler to build from source, which is **notoriously difficult to install on Windows**. Many users encountered build failures due to missing Visual Studio build tools or incompatible compiler versions.

**Solution**: We made dlib **optional** with a graceful fallback:
```python
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
```
When dlib is unavailable, the system automatically uses **OpenCV's Haar cascade** detectors for both face and eye detection. While less accurate than dlib's HOG + shape predictor, this ensures the project runs on any system with just `pip install opencv-python`.

---

### 7. Generating Synthetic Data for Testing Without the Full FG-NET Dataset

**Problem**: The FG-NET aging dataset requires manual download and has access restrictions. We needed a way to **test and demonstrate the system** without requiring users to download external datasets.

**Solution**: We built a **synthetic face data generator** (`setup_dataset.py`) that:
- Creates realistic grayscale face-like images (150×200) with synthetic aging effects.
- Generates multiple "age variants" per subject with controlled variations (blur, noise, contrast shifts).
- Produces 80 images (20 subjects × 4 ages each) that follow the same filename convention (`001A10.jpg`, `001A22.jpg`, etc.) as FG-NET.
- The synthetic data is small (~700KB total) and ships with the repository, allowing anyone to `git clone` and immediately run training and evaluation.

---

## 📊 Evaluation

The system is evaluated using the **Cumulative Match Characteristic (CMC)** curve, which plots recognition accuracy as a function of rank. A **leave-one-out** protocol is used: each image serves as a probe while all remaining images form the gallery.

| Metric | Value |
|---|---|
| Evaluation Protocol | Leave-one-out |
| Dataset | FG-NET / Synthetic |
| Feature Types | Dense SIFT + MLBP |
| Total Feature Slices | 70 |
| Total Sub-classifiers | 3,500 |
| Score Fusion | Sum of min-max normalized scores |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **NumPy / SciPy** | Matrix operations, eigendecomposition, linear algebra |
| **scikit-learn** | PCA, LDA baseline comparison |
| **OpenCV** | Face detection, SIFT descriptors, image processing |
| **dlib** | Facial landmark detection (optional) |
| **scikit-image** | Local Binary Pattern computation |
| **Streamlit** | Interactive web demo |
| **Matplotlib / Plotly** | CMC curve visualization |
| **tqdm** | Progress bars during training |
| **joblib** | Model serialization |

---

## 📖 Reference

```
@article{li2011discriminative,
  title     = {A Discriminative Model for Age Invariant Face Recognition},
  author    = {Li, Zhifeng and Park, Unsang and Jain, Anil K.},
  journal   = {IEEE Transactions on Information Forensics and Security},
  volume    = {6},
  number    = {3},
  pages     = {1028--1037},
  year      = {2011},
  publisher = {IEEE}
}
```

---

## 📝 License

This project is for academic and research purposes only.
