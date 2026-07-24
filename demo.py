"""
Streamlit Demo — Age Invariant Face Recognition.

Interactive web application for demonstrating the MFDA-based
age-invariant face recognition system.

Usage:
  streamlit run demo.py
"""

import os, sys
import numpy as np
import cv2
import streamlit as st
from PIL import Image
import io
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.preprocessing import FacePreprocessor
from src.feature_extraction import DenseFeatureExtractor
from src.classifier import AgeInvariantFaceRecognizer


# ─── Page Config ───
st.set_page_config(
    page_title="Age Invariant Face Recognition",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    color: white;
    text-align: center;
    box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
}
.main-header h1 {
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.main-header p {
    font-size: 1rem;
    opacity: 0.9;
    margin-top: 0.5rem;
}

.metric-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 1.5rem;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-card h3 { font-size: 2rem; color: #667eea; margin: 0; }
.metric-card p { color: #555; margin: 0.3rem 0 0; font-size: 0.9rem; }

.result-card {
    background: white;
    border: 2px solid #e0e0e0;
    border-radius: 12px;
    padding: 1rem;
    margin: 0.5rem 0;
    transition: all 0.2s;
}
.result-card:hover {
    border-color: #667eea;
    box-shadow: 0 4px 20px rgba(102, 126, 234, 0.15);
}

.step-badge {
    display: inline-block;
    background: #667eea;
    color: white;
    width: 30px; height: 30px;
    border-radius: 50%;
    text-align: center;
    line-height: 30px;
    font-weight: 600;
    margin-right: 8px;
}

.sidebar-info {
    background: rgba(102, 126, 234, 0.08);
    border-left: 4px solid #667eea;
    padding: 1rem;
    border-radius: 0 8px 8px 0;
    margin: 1rem 0;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_system():
    """Load preprocessor and feature extractor."""
    preprocessor = FacePreprocessor()
    extractor = DenseFeatureExtractor()
    recognizer = AgeInvariantFaceRecognizer()

    model_path = os.path.join(config.MODELS_DIR, "mfda_model.pkl")
    if os.path.exists(model_path):
        recognizer.load_model(model_path)

    return preprocessor, extractor, recognizer


def pil_to_cv2(pil_image):
    """Convert PIL Image to OpenCV format."""
    img_array = np.array(pil_image)
    if len(img_array.shape) == 3:
        return cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    return img_array


def cv2_to_pil(cv2_image):
    """Convert OpenCV image to PIL format."""
    if len(cv2_image.shape) == 2:
        return Image.fromarray(cv2_image)
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


def main():
    preprocessor, extractor, recognizer = load_system()

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Age Invariant Face Recognition</h1>
        <p>Discriminative Model using Dense SIFT + MLBP with Multi-Feature Discriminant Analysis</p>
        <p style="font-size:0.8rem; opacity:0.7;">Based on Li, Park, Jain — IEEE TIFS, 2011</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ System Info")
        st.markdown(f"""
        <div class="sidebar-info">
            <strong>Image Size:</strong> {config.IMAGE_WIDTH}×{config.IMAGE_HEIGHT}<br>
            <strong>Patch Sizes:</strong> 16×16, 32×32<br>
            <strong>Feature Types:</strong> SIFT + MLBP<br>
            <strong>Total Slices:</strong> 70<br>
            <strong>Classifiers/Slice:</strong> {config.CLASSIFIERS_PER_SLICE}<br>
            <strong>Total Classifiers:</strong> {70 * config.CLASSIFIERS_PER_SLICE}
        </div>
        """, unsafe_allow_html=True)

        model_loaded = recognizer.mfda.is_trained
        st.markdown(f"**Model Status:** {'✅ Loaded' if model_loaded else '❌ Not loaded'}")

        st.markdown("---")
        st.markdown("### 📖 About")
        st.markdown("""
        This system recognizes faces across different ages using:

        1. **Dense local features** (SIFT + MLBP) extracted from overlapping patches
        2. **MFDA** — Multi-Feature Discriminant Analysis combining PCA + LDA with random subspace and bagging
        3. **Score-level fusion** across 3,500 sub-classifiers
        """)

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🖼️ Preprocessing", "📊 Feature Extraction",
        "🔍 Face Matching", "📈 Evaluation"
    ])

    # ─── Tab 1: Preprocessing ───
    with tab1:
        st.markdown("## <span class='step-badge'>1</span> Face Preprocessing Pipeline",
                     unsafe_allow_html=True)
        st.markdown("Upload a face image to see the preprocessing steps from the paper.")

        uploaded = st.file_uploader("Upload a face image", type=['jpg', 'jpeg', 'png', 'bmp'],
                                     key="preprocess_upload")

        if uploaded:
            pil_img = Image.open(uploaded)
            cv2_img = pil_to_cv2(pil_img)

            with st.spinner("Processing..."):
                gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY) if len(cv2_img.shape) == 3 else cv2_img
                processed, steps = preprocessor.preprocess(cv2_img, return_steps=True)

            cols = st.columns(4)
            step_names = ['original', 'face_detection', 'aligned', 'equalized']
            step_labels = ['Original', 'Face Detection', 'Aligned & Cropped', 'Histogram Equalized']

            for col, name, label in zip(cols, step_names, step_labels):
                with col:
                    if name in steps:
                        img = steps[name]
                        if len(img.shape) == 3:
                            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=label, use_container_width=True)
                        else:
                            st.image(img, caption=label, use_container_width=True)

            st.success(f"✅ Preprocessed to {config.IMAGE_WIDTH}×{config.IMAGE_HEIGHT} pixels")

    # ─── Tab 2: Feature Extraction ───
    with tab2:
        st.markdown("## <span class='step-badge'>2</span> Dense Feature Extraction",
                     unsafe_allow_html=True)
        st.markdown("Visualize the SIFT and MLBP features extracted from face patches.")

        uploaded2 = st.file_uploader("Upload a face image", type=['jpg', 'jpeg', 'png', 'bmp'],
                                      key="feature_upload")

        if uploaded2:
            pil_img = Image.open(uploaded2)
            cv2_img = pil_to_cv2(pil_img)

            with st.spinner("Extracting features..."):
                gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY) if len(cv2_img.shape) == 3 else cv2_img
                processed = preprocessor.preprocess(cv2_img)
                slices = extractor.extract_features(processed)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 🔲 Patch Grid (32×32)")
                vis_32 = extractor.visualize_patches(processed, patch_size=32)
                st.image(cv2.cvtColor(vis_32, cv2.COLOR_BGR2RGB), use_container_width=True)

                st.markdown("### 🔲 Patch Grid (16×16)")
                vis_16 = extractor.visualize_patches(processed, patch_size=16)
                st.image(cv2.cvtColor(vis_16, cv2.COLOR_BGR2RGB), use_container_width=True)

            with col2:
                st.markdown("### 🔵 LBP Maps")
                for radius, n_pts in zip(config.MLBP_RADII, config.MLBP_POINTS):
                    lbp_vis = extractor.visualize_lbp(processed, radius, n_pts)
                    st.image(lbp_vis, caption=f"LBP (R={radius}, P={n_pts})",
                             use_container_width=True, clamp=True)

            # Feature statistics
            st.markdown("### 📊 Feature Statistics")
            mcols = st.columns(4)
            mcols[0].metric("Total Slices", len(slices))
            mcols[1].metric("SIFT Dim/Patch", config.SIFT_DIM)
            mcols[2].metric("MLBP Dim/Patch", config.MLBP_DIM)
            total_dim = sum(s.shape[0] for s in slices)
            mcols[3].metric("Total Features", f"{total_dim:,}")

    # ─── Tab 3: Face Matching ───
    with tab3:
        st.markdown("## <span class='step-badge'>3</span> Face Matching (Verification)",
                     unsafe_allow_html=True)
        st.markdown("Upload two face images to check if they are the same person across age.")

        c1, c2 = st.columns(2)
        with c1:
            img1 = st.file_uploader("Image 1 (e.g., young)", type=['jpg','jpeg','png','bmp'],
                                     key="match1")
        with c2:
            img2 = st.file_uploader("Image 2 (e.g., old)", type=['jpg','jpeg','png','bmp'],
                                     key="match2")

        if img1 and img2:
            pil1 = Image.open(img1)
            pil2 = Image.open(img2)

            c1, c2 = st.columns(2)
            with c1: st.image(pil1, caption="Image 1", use_container_width=True)
            with c2: st.image(pil2, caption="Image 2", use_container_width=True)

            if st.button("🔍 Compare Faces", type="primary", use_container_width=True):
                with st.spinner("Analyzing..."):
                    cv2_1 = pil_to_cv2(pil1)
                    cv2_2 = pil_to_cv2(pil2)
                    is_same, similarity = recognizer.verify(cv2_1, cv2_2)

                st.markdown("---")
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.metric("Similarity Score", f"{similarity:.4f}")
                with rc2:
                    if is_same:
                        st.success("✅ **SAME PERSON** — Faces match across age!")
                    else:
                        st.error("❌ **DIFFERENT PEOPLE** — Faces do not match.")

    # ─── Tab 4: Evaluation ───
    with tab4:
        st.markdown("## <span class='step-badge'>4</span> Evaluation Results",
                     unsafe_allow_html=True)

        # Check for saved plots
        cmc_path = os.path.join(config.PLOTS_DIR, "cmc_curve_mfda.png")
        comparison_path = os.path.join(config.PLOTS_DIR, "cmc_comparison.png")

        if os.path.exists(cmc_path):
            st.markdown("### CMC Curve — MFDA")
            st.image(cmc_path, use_container_width=True)

        if os.path.exists(comparison_path):
            st.markdown("### MFDA vs LDA Comparison")
            st.image(comparison_path, use_container_width=True)

        # Check for report
        report_path = os.path.join(config.PLOTS_DIR, "report_mfda.txt")
        if os.path.exists(report_path):
            st.markdown("### Evaluation Report")
            with open(report_path, 'r') as f:
                st.code(f.read())

        if not any(os.path.exists(p) for p in [cmc_path, comparison_path, report_path]):
            st.info("No evaluation results found. Run `python test.py` first to generate results.")

        st.markdown("---")
        st.markdown("### 🏗️ System Architecture")
        st.markdown("""
        ```
        Input Image
            │
            ├─▶ Face Detection (dlib / OpenCV)
            ├─▶ Eye Alignment & Normalization
            ├─▶ Histogram Equalization
            │       ↓
            │   150×200 Grayscale Face
            │       ↓
            ├─▶ Dense SIFT (16×16 + 32×32 patches)
            ├─▶ Dense MLBP (16×16 + 32×32 patches)
            │       ↓
            │   70 Feature Slices
            │       ↓
            ├─▶ MFDA: 10 Random PCA Subspaces × 5 Bagged LDA
            │       ↓
            │   3,500 Sub-classifiers
            │       ↓
            ├─▶ Min-Max Normalization
            ├─▶ Score-Sum Fusion
            │       ↓
            └─▶ Final Recognition Decision
        ```
        """)


if __name__ == "__main__":
    main()
