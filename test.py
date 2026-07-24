"""
Testing Entry Point for Age Invariant Face Recognition.

Evaluates the trained MFDA model using leave-one-out protocol
and generates CMC curves and evaluation reports.

Usage:
  python test.py                           # Evaluate with defaults
  python test.py --model path/to/model.pkl # Custom model
  python test.py --compare-lda             # Compare MFDA vs LDA
"""

import os, sys, argparse, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.utils import load_fgnet_dataset, display_results_table
from src.classifier import AgeInvariantFaceRecognizer
from src.evaluation import (
    evaluate_leave_one_out, generate_evaluation_report,
    plot_cmc_curve, compute_cmc_curve
)
from setup_dataset import setup_dataset


def run_baseline_lda(subjects, dataset_path):
    """Run baseline LDA (Fisherface) for comparison with MFDA."""
    from src.preprocessing import FacePreprocessor
    from src.feature_extraction import DenseFeatureExtractor
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from tqdm import tqdm
    import cv2

    print("\n[INFO] Running baseline LDA (Fisherface) for comparison...")
    preprocessor = FacePreprocessor()
    extractor = DenseFeatureExtractor()

    # Collect all data
    all_features = []
    all_labels = []
    all_raw_pixels = []

    for sid, images in tqdm(subjects.items(), desc="Preparing LDA data"):
        for img_path, age in images:
            try:
                img = preprocessor.preprocess_from_file(img_path)
                features = extractor.extract_features(img)
                concat_features = np.concatenate(features)
                all_features.append(concat_features)
                all_labels.append(sid)
                all_raw_pixels.append(img.flatten().astype(np.float64))
            except Exception as e:
                pass

    all_labels = np.array(all_labels)
    n_total = len(all_features)

    results = {}

    # LDA on raw pixels (Fisherface baseline)
    print("[INFO] Evaluating LDA on raw pixels (Fisherface)...")
    X_pixels = np.array(all_raw_pixels)
    n_classes = len(np.unique(all_labels))
    n_components = min(n_classes - 1, X_pixels.shape[1], X_pixels.shape[0] - 1)

    if n_components > 0:
        correct_at_rank_pixel = {}
        max_rank = min(config.MAX_RANK, n_total - 1)

        for i in tqdm(range(n_total), desc="LOO - Fisherface"):
            X_train = np.delete(X_pixels, i, axis=0)
            y_train = np.delete(all_labels, i)
            X_test = X_pixels[i:i+1]

            try:
                lda = LinearDiscriminantAnalysis(n_components=min(n_components, len(np.unique(y_train))-1))
                X_train_lda = lda.fit_transform(X_train, y_train)
                X_test_lda = lda.transform(X_test)

                # Nearest mean classifier
                classes = np.unique(y_train)
                class_means = {}
                for c in classes:
                    class_means[c] = np.mean(X_train_lda[y_train == c], axis=0)

                dists = [(c, np.linalg.norm(X_test_lda[0] - m)) for c, m in class_means.items()]
                dists.sort(key=lambda x: x[1])

                for rank_idx, (pred_label, _) in enumerate(dists):
                    if pred_label == all_labels[i]:
                        for r in range(rank_idx, max_rank):
                            correct_at_rank_pixel[r] = correct_at_rank_pixel.get(r, 0) + 1
                        break
            except Exception:
                pass

        ranks = np.arange(1, max_rank + 1)
        accs = np.array([correct_at_rank_pixel.get(r, 0) / n_total for r in range(max_rank)])
        results['LDA (Raw Pixels)'] = (ranks, accs)

    # LDA on SIFT features
    print("[INFO] Evaluating LDA on SIFT features...")
    # Use first SIFT slice concatenated
    X_sift = np.array(all_features)

    # Reduce dimensionality with PCA first
    from sklearn.decomposition import PCA
    n_pca = min(200, X_sift.shape[0] - 1, X_sift.shape[1])
    pca = PCA(n_components=n_pca, random_state=42)
    X_sift_pca = pca.fit_transform(X_sift)

    correct_at_rank_sift = {}
    max_rank = min(config.MAX_RANK, n_total - 1)

    for i in tqdm(range(n_total), desc="LOO - LDA+Features"):
        X_train = np.delete(X_sift_pca, i, axis=0)
        y_train = np.delete(all_labels, i)
        X_test = X_sift_pca[i:i+1]

        try:
            n_comp = min(len(np.unique(y_train)) - 1, X_train.shape[1])
            lda = LinearDiscriminantAnalysis(n_components=max(1, n_comp))
            X_train_lda = lda.fit_transform(X_train, y_train)
            X_test_lda = lda.transform(X_test)

            classes = np.unique(y_train)
            class_means = {}
            for c in classes:
                class_means[c] = np.mean(X_train_lda[y_train == c], axis=0)

            dists = [(c, np.linalg.norm(X_test_lda[0] - m)) for c, m in class_means.items()]
            dists.sort(key=lambda x: x[1])

            for rank_idx, (pred_label, _) in enumerate(dists):
                if pred_label == all_labels[i]:
                    for r in range(rank_idx, max_rank):
                        correct_at_rank_sift[r] = correct_at_rank_sift.get(r, 0) + 1
                    break
        except Exception:
            pass

    ranks = np.arange(1, max_rank + 1)
    accs = np.array([correct_at_rank_sift.get(r, 0) / n_total for r in range(max_rank)])
    results['LDA (SIFT+MLBP Features)'] = (ranks, accs)

    return results


def main():
    parser = argparse.ArgumentParser(description="Test MFDA System")
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--compare-lda', action='store_true',
                        help="Also run LDA baseline for comparison")
    parser.add_argument('--n-subjects', type=int, default=30)
    parser.add_argument('--images-per-subject', type=int, default=5)
    args = parser.parse_args()

    print("\n" + "="*70)
    print("  AGE INVARIANT FACE RECOGNITION — EVALUATION")
    print("  Based on: Li, Park, Jain (IEEE TIFS, 2011)")
    print("="*70)

    start_time = time.time()

    # Setup dataset
    if args.dataset:
        dataset_path = args.dataset
    else:
        dataset_path, _ = setup_dataset(
            use_synthetic=args.synthetic or True,
            n_subjects=args.n_subjects,
            images_per_subject=args.images_per_subject
        )

    subjects = load_fgnet_dataset(dataset_path)

    # Load model
    model_path = args.model or os.path.join(config.MODELS_DIR, "mfda_model.pkl")
    recognizer = AgeInvariantFaceRecognizer()

    if os.path.exists(model_path):
        recognizer.load_model(model_path)
    else:
        print(f"[WARN] No trained model found at {model_path}")
        print("[INFO] Training a new model first...")
        recognizer.train(subjects, use_preprocessed=False)
        recognizer.save_model(model_path)

    # Run leave-one-out evaluation
    print("\n[INFO] Running leave-one-out evaluation...")
    results, cmc_data = evaluate_leave_one_out(recognizer, subjects)

    # Generate report
    generate_evaluation_report(results, cmc_data, method_name="MFDA")

    # Compare with LDA baseline if requested
    if args.compare_lda:
        lda_results = run_baseline_lda(subjects, dataset_path)
        lda_results['MFDA (Proposed)'] = cmc_data

        plot_cmc_curve(
            lda_results,
            save_path=os.path.join(config.PLOTS_DIR, "cmc_comparison.png"),
            title="CMC Curves: MFDA vs LDA Baselines"
        )

    elapsed = time.time() - start_time
    display_results_table({
        **results,
        'Evaluation Time': f"{elapsed:.1f}s"
    }, "EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
