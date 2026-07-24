"""
Evaluation Module for Age Invariant Face Recognition.

Implements performance evaluation metrics from the paper:
  - Cumulative Match Characteristic (CMC) curves
  - Rank-1 through Rank-N identification accuracy
  - Comparison plots between different methods
  - Confusion matrix visualization
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def compute_cmc_curve(probe_labels, gallery_labels, score_matrix, max_rank=None):
    """
    Compute Cumulative Match Characteristic (CMC) curve.

    The CMC curve answers: "Is the correct match in the top-k matches?"
    (Section III-A of the paper)

    Args:
        probe_labels: (N_probe,) true labels of probe images
        gallery_labels: (N_gallery,) labels of gallery images
        score_matrix: (N_probe, N_gallery) similarity scores
                      Higher score = more similar
        max_rank: Maximum rank to compute (default: config.MAX_RANK)

    Returns:
        ranks: Array of rank values [1, 2, ..., max_rank]
        accuracies: Cumulative recognition accuracy at each rank
    """
    if max_rank is None:
        max_rank = min(config.MAX_RANK, len(gallery_labels))

    n_probes = len(probe_labels)
    rank_hits = np.zeros(max_rank, dtype=np.float64)

    for i in range(n_probes):
        # Sort gallery by descending score
        sorted_indices = np.argsort(score_matrix[i])[::-1]
        sorted_labels = gallery_labels[sorted_indices]

        # Find the rank of the correct match
        correct_ranks = np.where(sorted_labels == probe_labels[i])[0]
        if len(correct_ranks) > 0:
            best_rank = correct_ranks[0]  # 0-indexed
            if best_rank < max_rank:
                rank_hits[best_rank:] += 1

    ranks = np.arange(1, max_rank + 1)
    accuracies = rank_hits / n_probes

    return ranks, accuracies


def compute_rank_n_accuracy(probe_labels, gallery_labels, score_matrix, rank=1):
    """
    Compute rank-N identification accuracy.

    Args:
        probe_labels: True labels of probes
        gallery_labels: Labels of gallery
        score_matrix: (N_probe, N_gallery) similarity scores
        rank: Rank to evaluate at

    Returns:
        accuracy: Fraction of probes correctly identified at given rank
    """
    ranks, accuracies = compute_cmc_curve(probe_labels, gallery_labels,
                                           score_matrix, max_rank=rank)
    return accuracies[-1]


def plot_cmc_curve(results_dict, save_path=None, title="CMC Curve",
                   figsize=(10, 7)):
    """
    Plot CMC curves for multiple methods.

    Creates publication-quality plots similar to Figs. 8, 9, 13 in the paper.

    Args:
        results_dict: dict mapping method_name -> (ranks, accuracies)
        save_path: Path to save the plot (optional)
        title: Plot title
        figsize: Figure size
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=figsize)

    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0',
              '#00BCD4', '#795548', '#607D8B']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':']

    for idx, (method_name, (ranks, accuracies)) in enumerate(results_dict.items()):
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        ls = linestyles[idx % len(linestyles)]

        # Compute rank-1 accuracy for legend
        rank1_acc = accuracies[0] * 100

        ax.plot(ranks, accuracies * 100,
                color=color, marker=marker, linestyle=ls,
                linewidth=2.5, markersize=6, markevery=max(1, len(ranks)//10),
                label=f'{method_name} (Rank-1: {rank1_acc:.1f}%)',
                alpha=0.9)

    ax.set_xlabel('Rank', fontsize=14, fontweight='bold')
    ax.set_ylabel('Recognition Rate (%)', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    ax.legend(fontsize=11, loc='lower right', framealpha=0.9)
    ax.set_xlim([1, max(r.max() for r, _ in results_dict.values())])
    ax.set_ylim([0, 105])
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] CMC curve saved to {save_path}")

    plt.close()
    return fig


def plot_feature_comparison(results_dict, save_path=None):
    """
    Plot comparison of different feature representations with LDA.
    (Similar to Fig. 8 in the paper)
    """
    return plot_cmc_curve(
        results_dict,
        save_path=save_path,
        title="CMC Curves: LDA with Different Feature Representations"
    )


def plot_method_comparison(results_dict, save_path=None):
    """
    Plot comparison of different methods (MFDA vs LDA vs baselines).
    (Similar to Fig. 9 in the paper)
    """
    return plot_cmc_curve(
        results_dict,
        save_path=save_path,
        title="CMC Curves: Comparison of Age Invariant Face Recognition Methods"
    )


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path=None):
    """
    Plot confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Optional class name labels
        save_path: Path to save the plot
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xlabel('Predicted Label', fontsize=13)
    ax.set_ylabel('True Label', fontsize=13)
    ax.set_title('Confusion Matrix', fontsize=15, fontweight='bold')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Confusion matrix saved to {save_path}")

    plt.close()
    return fig


def evaluate_leave_one_out(recognizer, subjects_dict, use_preprocessed=False):
    """
    Perform leave-one-out evaluation as used in the FG-NET experiment.

    Each image serves as the probe once, with all remaining images as gallery.

    Args:
        recognizer: Trained AgeInvariantFaceRecognizer instance
        subjects_dict: dict mapping subject_id -> list of (image_path, age)
        use_preprocessed: If True, images are already preprocessed

    Returns:
        results: dict with evaluation metrics
        cmc_data: (ranks, accuracies) for CMC curve
    """
    from src.preprocessing import FacePreprocessor
    from src.feature_extraction import DenseFeatureExtractor
    import cv2

    preprocessor = FacePreprocessor()
    extractor = DenseFeatureExtractor()

    # Collect all images with their features
    print("\n[INFO] Preparing leave-one-out evaluation...")
    all_data = []  # list of (subject_id, image_path, age, features)

    from tqdm import tqdm

    for sid, images in tqdm(subjects_dict.items(), desc="Loading images"):
        for img_path, age in images:
            try:
                if use_preprocessed:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    if img.shape != (config.IMAGE_HEIGHT, config.IMAGE_WIDTH):
                        img = cv2.resize(img, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
                else:
                    img = preprocessor.preprocess_from_file(img_path)

                features = extractor.extract_features(img)
                all_data.append((sid, img_path, age, features))
            except Exception as e:
                print(f"\n[WARN] Skipping {img_path}: {e}")

    n_total = len(all_data)
    print(f"[INFO] Leave-one-out evaluation with {n_total} images")

    # Perform leave-one-out
    correct_at_rank = defaultdict(int)
    max_rank = min(config.MAX_RANK, n_total - 1)

    for i in tqdm(range(n_total), desc="Leave-one-out eval"):
        probe_sid, probe_path, probe_age, probe_features = all_data[i]

        # Gallery = all other images
        gallery_features = []
        gallery_labels = []

        for j in range(n_total):
            if i != j:
                gal_sid, _, _, gal_features = all_data[j]
                gallery_features.append(gal_features)
                gallery_labels.append(gal_sid)

        gallery_labels = np.array(gallery_labels)

        # Get scores using MFDA if trained, otherwise direct matching
        if recognizer.mfda.is_trained:
            scores = recognizer.mfda.predict_scores([probe_features])
            scores = scores[0]  # (N_classes,)

            # Map to gallery
            score_array = np.zeros(len(gallery_labels))
            for g_idx, g_label in enumerate(gallery_labels):
                class_idx = np.where(recognizer.mfda.class_labels == g_label)[0]
                if len(class_idx) > 0:
                    score_array[g_idx] = scores[class_idx[0]]
        else:
            # Direct cosine similarity
            probe_concat = np.concatenate(probe_features)
            score_array = np.zeros(len(gallery_labels))
            for g_idx, gal_feat in enumerate(gallery_features):
                gal_concat = np.concatenate(gal_feat)
                score_array[g_idx] = np.dot(probe_concat, gal_concat) / (
                    np.linalg.norm(probe_concat) * np.linalg.norm(gal_concat) + 1e-10
                )

        # Find rank of correct match
        sorted_indices = np.argsort(score_array)[::-1]
        sorted_labels = gallery_labels[sorted_indices]
        correct_positions = np.where(sorted_labels == probe_sid)[0]

        if len(correct_positions) > 0:
            best_rank = correct_positions[0]  # 0-indexed
            for r in range(best_rank, max_rank):
                correct_at_rank[r] += 1

    # Compute CMC
    ranks = np.arange(1, max_rank + 1)
    accuracies = np.array([correct_at_rank.get(r, 0) / n_total for r in range(max_rank)])

    # Compile results
    results = {
        'Rank-1 Accuracy': f"{accuracies[0]*100:.2f}%",
        'Rank-5 Accuracy': f"{accuracies[min(4, max_rank-1)]*100:.2f}%",
        'Rank-10 Accuracy': f"{accuracies[min(9, max_rank-1)]*100:.2f}%",
        'Total Images': n_total,
        'Total Subjects': len(subjects_dict),
    }

    return results, (ranks, accuracies)


def generate_evaluation_report(results, cmc_data, method_name="MFDA",
                                save_dir=None):
    """
    Generate a comprehensive evaluation report with plots.

    Args:
        results: dict of evaluation metrics
        cmc_data: (ranks, accuracies) tuple
        method_name: Name of the method
        save_dir: Directory to save report files
    """
    if save_dir is None:
        save_dir = config.PLOTS_DIR

    os.makedirs(save_dir, exist_ok=True)

    # Print results
    print("\n" + "="*70)
    print(f"  EVALUATION RESULTS: {method_name}")
    print("="*70)
    for key, value in results.items():
        print(f"  {key:30s}: {value}")
    print("="*70)

    # Plot CMC curve
    plot_cmc_curve(
        {method_name: cmc_data},
        save_path=os.path.join(save_dir, f"cmc_curve_{method_name.lower().replace(' ', '_')}.png"),
        title=f"CMC Curve — {method_name}"
    )

    # Save results to text file
    report_path = os.path.join(save_dir, f"report_{method_name.lower().replace(' ', '_')}.txt")
    with open(report_path, 'w') as f:
        f.write(f"Evaluation Report: {method_name}\n")
        f.write("=" * 50 + "\n\n")
        for key, value in results.items():
            f.write(f"{key}: {value}\n")

    print(f"\n[INFO] Report saved to {report_path}")
