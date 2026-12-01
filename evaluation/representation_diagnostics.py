import argparse
import csv
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize
from data.dataloaders import load_test_indices, get_data
from data.eurosat import EuroSAT
from evaluation.utils import (
    get_aggregate_encoder_name,
    get_encoder_name,
    load_feature_metadata,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Characterize cached test features with k-means and 2-D t-SNE."
        )
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        action="append",
        required=True,
        help="Feature cache directory; repeat once for each encoder.",
    )
    parser.add_argument(
        "--test-pkl",
        type=Path,
        default=Path("datasets/eurosat_test_subset.pkl"),
        help="Pickle containing held-out test indices.",
    )
    parser.add_argument(
        "--eurosat-root",
        type=Path,
        default=Path("datasets/EuroSAT_RGB"),
        help="EuroSAT dataset directory used to resolve class names.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/runs/probes"))
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()

def fit_kmeans(features, labels, n_clusters, random_state, n_init=10):
    
    clusters = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state,
        ).fit_predict(features)
    
    metrics = {
        "nmi": float(normalized_mutual_info_score(labels, clusters)),
        "ari": float(adjusted_rand_score(labels, clusters)),
    }
    return metrics


def get_tsne_title(feature_dir, metadata, encoder):
    approach = metadata.get("approach")
    if approach is None:
        normalized_parts = " ".join(str(part).lower() for part in feature_dir.parts)
        if "random_baseline" in normalized_parts:
            approach = "random_baseline"
        elif "vicreg" in normalized_parts:
            approach = "vicreg"
        elif "distillation" in normalized_parts:
            approach = "distillation"
        elif "dino" in normalized_parts or "teacher" in normalized_parts:
            approach = "teacher_encoding"

    if approach == "random_baseline":
        return "Random Baseline (Row A)"
    if approach == "vicreg":
        return "VICReg (Row B)"
    if approach == "distillation":
        projector_type = str(metadata.get("projector_type", "")).lower()
        if not projector_type:
            normalized = " ".join(
                str(part).lower() for part in feature_dir.parts
            )
            projector_type = "linear" if "projector_linear" in normalized else "mlp"
        return f"Distillation - {projector_type.upper()} (Row C)"
    if approach == "teacher_encoding":
        return "DINO ViT-S/16 (Row D)"
    return get_aggregate_encoder_name(encoder)


def main():
    args = parse_args()

    test_indices = load_test_indices(args.test_pkl)
    class_names = EuroSAT(root=args.eurosat_root).classes
    encoder_data = []
    reference_labels = None

    for feature_dir in args.features_dir:
        features, labels = get_data(test_indices, feature_dir)
        if features.ndim != 2 or features.shape[0] != test_indices.size:
            raise ValueError(
                f"Expected a 2-D feature matrix for {feature_dir} with "
                f"{test_indices.size} rows; got {features.shape}."
            )
        if not np.isfinite(features).all():
            raise ValueError(f"Features in {feature_dir} contain non-finite values.")

        labels = np.asarray(labels)
        if reference_labels is None:
            reference_labels = labels
        elif not np.array_equal(reference_labels, labels):
            raise ValueError(
                f"Test labels in {feature_dir} do not match the other feature caches."
            )

        # Unit-length features put embeddings from differently scaled encoders
        # on a comparable scale for these distance-based diagnostics.
        features = normalize(features, norm="l2")
        metadata = load_feature_metadata(feature_dir)
        encoder = get_encoder_name(feature_dir, metadata)
        title = get_tsne_title(feature_dir, metadata, encoder)
        encoder_data.append((encoder, title, features, labels))

    labels = reference_labels
    classes = np.unique(labels)
    if classes.size < 2:
        raise ValueError("At least two test classes are required for diagnostics.")
    if not np.issubdtype(classes.dtype, np.integer) or np.any(
        (classes < 0) | (classes >= len(class_names))
    ):
        raise ValueError(
            "Test labels must be integer class indices present in the EuroSAT dataset."
        )
    if args.perplexity <= 0 or args.perplexity >= test_indices.size:
        raise ValueError(
            f"t-SNE perplexity must be greater than 0 and less than the "
            f"number of test samples ({test_indices.size})."
        )

    metrics = []
    projections = []
    for encoder, title, features, encoder_labels in encoder_data:
        clusters = KMeans(
            n_clusters=classes.size,
            n_init=10,
            random_state=args.random_state,
        ).fit_predict(features)
        metrics.append({
            "encoder": encoder,
            "n_test_samples": int(encoder_labels.size),
            "n_classes": int(classes.size),
            "nmi": float(normalized_mutual_info_score(encoder_labels, clusters)),
            "ari": float(adjusted_rand_score(encoder_labels, clusters)),
        })

        coordinates = TSNE(
            n_components=2,
            perplexity=args.perplexity,
            init="pca",
            learning_rate="auto",
            n_iter=1000,
            random_state=args.random_state,
        ).fit_transform(features)
        projections.append((encoder, title, coordinates))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "representation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)

    projection_rows = []
    for encoder, _, coordinates in projections:
        projection_rows.extend({
            "encoder": encoder,
            "dataset_index": int(dataset_index),
            "label": label,
            "x": float(coordinate[0]),
            "y": float(coordinate[1]),
        } for dataset_index, label, coordinate in zip(
            test_indices, labels, coordinates
        ))
    projection_path = args.output_dir / "tsne_coordinates.csv"
    with projection_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=projection_rows[0].keys())
        writer.writeheader()
        writer.writerows(projection_rows)

    n_encoders = len(encoder_data)
    ncols = min(2, n_encoders)
    nrows = (n_encoders + ncols - 1) // ncols
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7 * ncols, 5.5 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    color_map = plt.get_cmap("tab20", classes.size)
    for axis, (_, title, coordinates) in zip(axes.flat, projections):
        for class_index, label in enumerate(classes):
            selected = labels == label
            axis.scatter(
                coordinates[selected, 0],
                coordinates[selected, 1],
                s=10,
                alpha=0.7,
                color=color_map(class_index),
                label=class_names[int(label)],
                rasterized=True,
            )
        axis.set_title(title)
        axis.set_xlabel("t-SNE 1")
        axis.set_ylabel("t-SNE 2")

    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    if n_encoders < axes.size:
        legend_axis = axes.flat[n_encoders]
        legend_axis.set_axis_off()
        legend_axis.legend(
            handles,
            legend_labels,
            title="Class",
            loc="center",
        )
        for axis in axes.flat[n_encoders + 1:]:
            axis.set_visible(False)
    else:
        figure.legend(
            handles,
            legend_labels,
            title="Class",
            loc="outside right center",
        )
    plot_path = args.output_dir / "tsne_projections.png"
    figure.savefig(plot_path, dpi=200)
    plt.close(figure)

    print(f"Saved k-means NMI/ARI results to {metrics_path}")
    print(f"Saved t-SNE coordinates to {projection_path}")
    print(f"Saved projection panel to {plot_path}")


if __name__ == "__main__":
    main()
