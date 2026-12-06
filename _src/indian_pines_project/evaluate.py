from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from gan_kltn.data import CLASS_NAMES, PreparedData
from gan_kltn.metrics import classification_metrics
from gan_kltn.training import predict_in_batches, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá classifier trên test khóa của giao thức B")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--model", required=True, help="Đường dẫn classifier.keras")
    parser.add_argument("--output-dir", default="evaluation")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = PreparedData.load(args.cache)
    model = tf.keras.models.load_model(args.model)
    probability = predict_in_batches(model, data.x_test)
    metrics = classification_metrics(data.y_test, probability)
    save_json(metrics, output / "metrics.json")
    pd.DataFrame(metrics["per_class"]).to_csv(output / "per_class.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        output / "confusion_matrix.csv"
    )
    test_map = np.zeros_like(data.ground_truth, dtype=np.int16)
    prediction = probability.argmax(axis=1) + 1
    test_map[data.test_coords[:, 0], data.test_coords[:, 1]] = prediction
    np.save(output / "test_prediction_map.npy", test_map)
    print({k: metrics[k] for k in ("oa", "aa", "macro_f1", "g_mean", "kappa", "nll", "brier")})


if __name__ == "__main__":
    main()

