"""
Training Entry Point for Age Invariant Face Recognition.

Usage:
  python train.py                          # Auto-detect dataset
  python train.py --synthetic              # Use synthetic data
  python train.py --reduced                # Faster training
"""

import os, sys, argparse, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.utils import load_fgnet_dataset, display_results_table
from src.classifier import AgeInvariantFaceRecognizer
from setup_dataset import setup_dataset


def main():
    parser = argparse.ArgumentParser(description="Train MFDA System")
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--n-subjects', type=int, default=30)
    parser.add_argument('--images-per-subject', type=int, default=5)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--reduced', action='store_true')
    args = parser.parse_args()

    print("\n" + "="*70)
    print("  AGE INVARIANT FACE RECOGNITION — TRAINING")
    print("  Based on: Li, Park, Jain (IEEE TIFS, 2011)")
    print("="*70)

    start_time = time.time()

    # Dataset setup
    if args.dataset:
        dataset_path, is_synthetic = args.dataset, False
    else:
        dataset_path, is_synthetic = setup_dataset(
            use_synthetic=args.synthetic or True,
            n_subjects=args.n_subjects,
            images_per_subject=args.images_per_subject
        )

    subjects = load_fgnet_dataset(dataset_path)
    if not subjects:
        print("[ERROR] No subjects loaded."); sys.exit(1)

    # Reduced parameters for speed
    if args.reduced:
        config.NUM_RANDOM_SUBSPACES = 3
        config.NUM_BAGGING_ITERATIONS = 2
        config.PCA_TOTAL_DIM = 100
        config.PCA_FIXED_DIM = 80
        config.PCA_RANDOM_DIM = 20
        config.NUM_CLOSEST_PAIRS = 1000
        config.NUM_SAMPLED_PAIRS = 200

    # Train
    recognizer = AgeInvariantFaceRecognizer()
    recognizer.train(subjects, use_preprocessed=False)
    recognizer.build_gallery(subjects, strategy='all', use_preprocessed=False)

    # Save
    output_path = args.output or os.path.join(config.MODELS_DIR, "mfda_model.pkl")
    recognizer.save_model(output_path)

    elapsed = time.time() - start_time
    display_results_table({
        'Dataset': dataset_path,
        'Synthetic': str(is_synthetic),
        'Subjects': len(subjects),
        'Images': sum(len(v) for v in subjects.values()),
        'Model Path': output_path,
        'Time': f"{elapsed:.1f}s",
    }, "TRAINING SUMMARY")

if __name__ == "__main__":
    main()
