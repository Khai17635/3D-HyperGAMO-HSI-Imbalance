from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from gan_kltn.data import PreparedData
from gan_kltn.metrics import classification_metrics
from gan_kltn.models import build_classifier
from gan_kltn.training import (
    BalancedBatchSampler,
    ShuffledBatchSampler,
    predict_in_batches,
    save_json,
    set_global_seed,
)


DEFAULTS = {
    "cnn": {"learning_rate": 2e-4, "updates": 13622},
    "ros": {"learning_rate": 5e-4, "updates": 27244},
    "class_weight": {"learning_rate": 1e-3, "updates": 9452},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện ba baseline 3D-CNN của luận văn")
    parser.add_argument("--cache", required=True, help="File .npz do prepare_data.py tạo")
    parser.add_argument("--method", choices=DEFAULTS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    defaults = DEFAULTS[args.method]
    updates = args.updates if args.updates is not None else defaults["updates"]
    learning_rate = args.learning_rate if args.learning_rate is not None else defaults["learning_rate"]
    output_dir = Path(args.output_dir or f"runs/{args.method}_seed_{args.seed}")
    output_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = PreparedData.load(args.cache)
    model = build_classifier(input_shape=data.x_train.shape[1:])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(reduction="none")
    if args.method == "ros":
        sampler = BalancedBatchSampler(data.y_train, args.batch_size, rng)
    else:
        sampler = ShuffledBatchSampler(len(data.y_train), args.batch_size, rng)
    counts = np.bincount(data.y_train, minlength=16)
    class_weights = len(data.y_train) / (16.0 * counts)

    history = []
    for step in range(1, updates + 1):
        indices = sampler.next()
        x = tf.convert_to_tensor(data.x_train[indices])
        y = tf.convert_to_tensor(data.y_train[indices])
        with tf.GradientTape() as tape:
            probability = model(x, training=True)
            per_sample = loss_fn(y, probability)
            if args.method == "class_weight":
                per_sample *= tf.gather(tf.constant(class_weights, tf.float32), y)
            loss = tf.reduce_mean(per_sample)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        if step == 1 or step % args.log_every == 0 or step == updates:
            row = {"update": step, "loss": float(loss.numpy())}
            history.append(row)
            print(row)

    model.save(output_dir / "classifier.keras")
    save_json(history, output_dir / "history.json")
    save_json(vars(args) | {"resolved_updates": updates, "resolved_learning_rate": learning_rate}, output_dir / "config.json")
    if not args.skip_test:
        probability = predict_in_batches(model, data.x_test)
        metrics = classification_metrics(data.y_test, probability)
        save_json(metrics, output_dir / "test_metrics.json")
        print({k: metrics[k] for k in ("oa", "aa", "macro_f1", "g_mean", "kappa")})


if __name__ == "__main__":
    main()

