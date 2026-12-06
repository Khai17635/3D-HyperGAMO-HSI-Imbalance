from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from gan_kltn.data import PreparedData, build_knn_graphs
from gan_kltn.metrics import classification_metrics
from gan_kltn.models import (
    LocalPatchHead,
    OriginalPatchHead,
    build_cfmu,
    build_classifier,
    build_discriminator,
)
from gan_kltn.training import ShuffledBatchSampler, predict_in_batches, save_json, set_global_seed


TRAINABLE_GAN_VARIANTS = {"original", "v2", "v3a"}


def _one_hot(labels: np.ndarray, classes: int = 16) -> tf.Tensor:
    return tf.one_hot(tf.convert_to_tensor(labels, dtype=tf.int32), classes)


def _apply(optimizer, tape, loss, variables) -> None:
    gradients = tape.gradient(loss, variables)
    pairs = [(g, v) for g, v in zip(gradients, variables) if g is not None]
    optimizer.apply_gradients(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện 3D-HyperGAMO, M4, V2 hoặc V3-A")
    parser.add_argument("--cache", required=True)
    parser.add_argument(
        "--variant",
        choices=["original", "clock_matched", "matched_ros", "random_local", "v2", "v3a"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--microbatch", type=int, default=7)
    parser.add_argument("--classifier-updates", type=int, default=8000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--beta-1", type=float, default=0.5)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    if args.classifier_updates % 2:
        parser.error("--classifier-updates phải là số chẵn vì mỗi vòng có hai update classifier")

    output_dir = Path(args.output_dir or f"runs/{args.variant}_seed_{args.seed}")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = PreparedData.load(args.cache)
    counts = np.bincount(data.y_train, minlength=16)
    majority_class = int(np.argmax(counts))
    minority_classes = [c for c in range(16) if c != majority_class]
    deficit = counts.max() - counts
    deficit_probability = deficit / deficit.sum()
    supports = {c: data.x_train[data.y_train == c] for c in minority_classes}
    needs_graph = args.variant in {"random_local", "v2", "v3a"}
    graphs = build_knn_graphs(data.x_train, data.y_train, k=3) if needs_graph else {}

    classifier = build_classifier(input_shape=data.x_train.shape[1:])
    discriminator = build_discriminator(input_shape=data.x_train.shape[1:])
    generator = build_cfmu(args.latent_dim)
    heads = {}
    for c in minority_classes:
        if args.variant == "original":
            heads[c] = OriginalPatchHead(supports[c], c)
        elif args.variant in {"v2", "v3a"}:
            heads[c] = LocalPatchHead(
                supports[c], graphs[c], c, rho=0.2, distance_bias=(args.variant == "v3a")
            )

    # Materialize every variable before building the shared Adam optimizer.
    sample_x = tf.convert_to_tensor(data.x_train[:2])
    sample_label = _one_hot(data.y_train[:2])
    classifier(sample_x)
    discriminator([sample_x, sample_label])
    sample_feature = generator([tf.zeros((2, args.latent_dim)), sample_label])
    for c, head in heads.items():
        if isinstance(head, LocalPatchHead):
            head(sample_feature, tf.constant([0, 1], tf.int32))
        else:
            head(sample_feature)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate, beta_1=args.beta_1)
    all_variables = classifier.trainable_variables + discriminator.trainable_variables + generator.trainable_variables
    for head in heads.values():
        all_variables += head.trainable_variables
    optimizer.build(all_variables)

    real_sampler = ShuffledBatchSampler(len(data.y_train), args.batch_size, rng)

    def sample_fake_labels(size: int) -> np.ndarray:
        return rng.choice(np.arange(16), size=size, p=deficit_probability).astype(np.int64)

    def generate_fake(labels: np.ndarray, training: bool = False) -> tf.Tensor:
        if args.variant in TRAINABLE_GAN_VARIANTS:
            label_one_hot = _one_hot(labels)
            noise = tf.convert_to_tensor(rng.normal(size=(len(labels), args.latent_dim)).astype(np.float32))
            feature = generator([noise, label_one_hot], training=training)
            fake = tf.zeros((len(labels), *data.x_train.shape[1:]), tf.float32)
            for c in minority_classes:
                positions = np.flatnonzero(labels == c)
                if not len(positions):
                    continue
                selected_feature = tf.gather(feature, positions)
                if isinstance(heads[c], LocalPatchHead):
                    anchors = rng.integers(0, len(supports[c]), size=len(positions), dtype=np.int32)
                    patches, _ = heads[c](selected_feature, tf.convert_to_tensor(anchors), training=training)
                else:
                    patches, _ = heads[c](selected_feature, training=training)
                fake = tf.tensor_scatter_nd_update(fake, positions[:, None], patches)
            return fake

        fake_numpy = np.empty((len(labels), *data.x_train.shape[1:]), dtype=np.float32)
        for c in minority_classes:
            positions = np.flatnonzero(labels == c)
            if not len(positions):
                continue
            anchors = rng.integers(0, len(supports[c]), size=len(positions))
            if args.variant == "matched_ros":
                fake_numpy[positions] = supports[c][anchors]
            else:
                neighbors = graphs[c][anchors]
                weights = rng.dirichlet(np.ones(3), size=len(positions)).astype(np.float32)
                local = (weights[:, :, None] * supports[c][neighbors].reshape(len(positions), 3, -1)).sum(axis=1)
                anchor_flat = supports[c][anchors].reshape(len(positions), -1)
                mixed = 0.8 * anchor_flat + 0.2 * local
                fake_numpy[positions] = mixed.reshape(len(positions), *data.x_train.shape[1:])
        return tf.convert_to_tensor(fake_numpy)

    history = []
    classifier_updates = 0
    while classifier_updates < args.classifier_updates:
        indices = real_sampler.next()
        real_x = tf.convert_to_tensor(data.x_train[indices])
        real_label = _one_hot(data.y_train[indices])
        with tf.GradientTape() as tape:
            prediction = classifier(real_x, training=True)
            loss_c_real = tf.reduce_mean(tf.square(real_label - prediction))
        _apply(optimizer, tape, loss_c_real, classifier.trainable_variables)
        classifier_updates += 1

        if args.variant in TRAINABLE_GAN_VARIANTS:
            target_real = tf.convert_to_tensor(1.0 - rng.uniform(0.0, 0.1, size=(len(indices), 1)), tf.float32)
            with tf.GradientTape() as tape:
                d_real = discriminator([real_x, real_label], training=True)
                loss_d_real = tf.reduce_mean(tf.square(target_real - d_real))
            _apply(optimizer, tape, loss_d_real, discriminator.trainable_variables)
        elif args.variant == "clock_matched":
            # Preserve the shared Adam clock position occupied by D_real.
            optimizer.iterations.assign_add(1)
            loss_d_real = tf.constant(np.nan, tf.float32)
        else:
            loss_d_real = tf.constant(np.nan, tf.float32)

        if args.variant == "clock_matched":
            replacement_indices = real_sampler.next()
            fake_labels = data.y_train[replacement_indices]
            fake_x = tf.convert_to_tensor(data.x_train[replacement_indices])
        else:
            fake_labels = sample_fake_labels(len(indices))
            fake_x = generate_fake(fake_labels, training=False)
        fake_label_one_hot = _one_hot(fake_labels)
        with tf.GradientTape() as tape:
            prediction = classifier(fake_x, training=True)
            loss_c_fake = tf.reduce_mean(tf.square(fake_label_one_hot - prediction))
        _apply(optimizer, tape, loss_c_fake, classifier.trainable_variables)
        classifier_updates += 1

        if args.variant in TRAINABLE_GAN_VARIANTS:
            target_fake = tf.convert_to_tensor(rng.uniform(0.0, 0.1, size=(len(indices), 1)), tf.float32)
            with tf.GradientTape() as tape:
                d_fake = discriminator([fake_x, fake_label_one_hot], training=True)
                loss_d_fake = tf.reduce_mean(tf.square(target_fake - d_fake))
            _apply(optimizer, tape, loss_d_fake, discriminator.trainable_variables)

            for c in minority_classes:
                route_labels_np = np.full(args.microbatch, c, dtype=np.int64)
                route_labels = _one_hot(route_labels_np)
                opposite = 1.0 - route_labels
                for objective in ("classifier", "discriminator"):
                    with tf.GradientTape() as tape:
                        route_noise = tf.convert_to_tensor(
                            rng.normal(size=(args.microbatch, args.latent_dim)).astype(np.float32)
                        )
                        feature = generator([route_noise, route_labels], training=True)
                        if isinstance(heads[c], LocalPatchHead):
                            anchors = rng.integers(0, len(supports[c]), size=args.microbatch, dtype=np.int32)
                            route_fake, _ = heads[c](feature, tf.convert_to_tensor(anchors), training=True)
                        else:
                            route_fake, _ = heads[c](feature, training=True)
                        if objective == "classifier":
                            score = classifier(route_fake, training=True)
                            route_loss = tf.reduce_mean(tf.square(opposite - score))
                        else:
                            score = discriminator([route_fake, route_labels], training=True)
                            route_loss = tf.reduce_mean(tf.square(tf.ones_like(score) - score))
                    route_variables = generator.trainable_variables + heads[c].trainable_variables
                    _apply(optimizer, tape, route_loss, route_variables)
            loss_d_fake_value = float(loss_d_fake.numpy())
        elif args.variant == "clock_matched":
            # D_fake and the 30 generator routes occupy the remaining 31 ticks.
            optimizer.iterations.assign_add(31)
            loss_d_fake_value = None
        else:
            loss_d_fake_value = None

        if (
            classifier_updates <= 2
            or classifier_updates % args.log_every == 0
            or classifier_updates >= args.classifier_updates
        ):
            row = {
                "classifier_updates": classifier_updates,
                "optimizer_iterations": int(optimizer.iterations.numpy()),
                "c_real": float(loss_c_real.numpy()),
                "c_fake": float(loss_c_fake.numpy()),
                "d_real": float(loss_d_real.numpy()) if args.variant in TRAINABLE_GAN_VARIANTS else None,
                "d_fake": loss_d_fake_value,
            }
            history.append(row)
            print(row)

    classifier.save(output_dir / "classifier.keras")
    save_json(history, output_dir / "history.json")
    save_json(vars(args), output_dir / "config.json")
    checkpoint_items = {
        "optimizer": optimizer,
        "classifier": classifier,
        "discriminator": discriminator,
        "generator": generator,
    }
    checkpoint_items.update({f"head_class_{c + 1}": head for c, head in heads.items()})
    checkpoint = tf.train.Checkpoint(**checkpoint_items)
    checkpoint.save(str(output_dir / "checkpoint"))

    if not args.skip_test:
        probability = predict_in_batches(classifier, data.x_test)
        metrics = classification_metrics(data.y_test, probability)
        save_json(metrics, output_dir / "test_metrics.json")
        print({k: metrics[k] for k in ("oa", "aa", "macro_f1", "g_mean", "kappa")})


if __name__ == "__main__":
    main()

