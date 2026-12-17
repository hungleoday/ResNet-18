"""Create t-SNE plots from trained Animals-10 ResNet-18 checkpoints.

The script samples the same stratified subset of the shared holdout test set
for all six experiments and compares two representations: pooled 512-D features
before `fc` and the 10-D logits after `fc`. It does not train or alter models.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


CLASSES = [
    "butterfly", "cat", "chicken", "cow", "dog",
    "elephant", "horse", "sheep", "spider", "squirrel",
]
MODES = ["head-only", "finetune"]
SCENARIOS = ["balanced", "unbalanced", "unbalanced_weighted"]
BASE_DIR = Path(__file__).resolve().parent


class ImageListDataset(Dataset):
    def __init__(self, rows: list[dict], split_root: Path):
        self.rows = rows
        self.split_root = split_root
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.split_root / Path(row["relative_path"])
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        label = CLASSES.index(row["actual_class"])
        return tensor, label


def load_sample(prediction_csv: Path, per_class: int, seed: int) -> list[dict]:
    by_class = {name: [] for name in CLASSES}
    with prediction_csv.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            by_class[row["actual_class"]].append({
                "image_name": row["image_name"],
                "relative_path": row["relative_path"],
                "actual_class": row["actual_class"],
            })
    rng = random.Random(seed)
    sample = []
    for class_name in CLASSES:
        candidates = by_class[class_name]
        if len(candidates) < per_class:
            raise ValueError(f"Only {len(candidates)} test images for {class_name}; requested {per_class}.")
        sample.extend(rng.sample(candidates, per_class))
    rng.shuffle(sample)
    return sample


def make_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return model


@torch.inference_mode()
def get_features(model: nn.Module, loader: DataLoader, device: torch.device):
    features, logits_list, labels, predictions, confidences = [], [], [], [], []
    for images, targets in loader:
        images = images.to(device)
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x).flatten(1)
        logits = model.fc(x)
        probabilities = torch.softmax(logits, dim=1)
        conf, pred = probabilities.max(dim=1)
        features.append(x.cpu().numpy())
        logits_list.append(logits.cpu().numpy())
        labels.append(targets.numpy())
        predictions.append(pred.cpu().numpy())
        confidences.append(conf.cpu().numpy())
    return (
        np.concatenate(features),
        np.concatenate(logits_list),
        np.concatenate(labels),
        np.concatenate(predictions),
        np.concatenate(confidences),
    )


def reduce_tsne(features: np.ndarray, seed: int, perplexity: float, iterations: int) -> np.ndarray:
    import inspect
    kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "init": "pca",
        "learning_rate": "auto",
        "random_state": seed,
        "verbose": 1,
    }
    parameters = inspect.signature(TSNE).parameters
    kwargs["max_iter" if "max_iter" in parameters else "n_iter"] = iterations
    return TSNE(**kwargs).fit_transform(features)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize Animals-10 ResNet-18 embeddings with t-SNE")
    parser.add_argument("--split-root", type=Path, default=BASE_DIR / "animals10_splits")
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "animals10_singlelabel")
    parser.add_argument("--per-class", type=int, default=150, help="Stratified sample count per class (150 gives 1,500 images).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    prediction_csv = args.results_dir / "predictions_balanced_test.csv"
    if not prediction_csv.is_file():
        raise FileNotFoundError(f"Missing test predictions: {prediction_csv}")
    sample = load_sample(prediction_csv, args.per_class, args.seed)
    if args.perplexity >= len(sample):
        raise ValueError("t-SNE perplexity must be smaller than the number of sampled images.")
    dataset = ImageListDataset(sample, args.split_root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    output_dir = args.results_dir / "tsne"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "relative_path", "actual_class"])
        writer.writeheader()
        writer.writerows(sample)

    panel_results = {"pre_fc_512d": [], "post_fc_logits_10d": []}
    embedding_rows = []
    for scenario in SCENARIOS:
        for mode in MODES:
            mode_dir = mode.replace("-", "_")
            checkpoint_path = args.results_dir / scenario / mode_dir / "best.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
            print(f"Extracting features: {scenario}/{mode} on {device} ({len(sample)} images)", flush=True)
            model = make_model(checkpoint_path, device)
            features, logits, labels, predictions, confidences = get_features(model, loader, device)
            del model
            accuracy = float(accuracy_score(labels, predictions))
            macro_f1 = float(f1_score(labels, predictions, labels=np.arange(len(CLASSES)), average="macro", zero_division=0))
            for representation, values in (("pre_fc_512d", features), ("post_fc_logits_10d", logits)):
                coords = reduce_tsne(values, args.seed, args.perplexity, args.iterations)
                panel_results[representation].append({
                    "scenario": scenario, "mode": mode, "coordinates": coords,
                    "labels": labels, "predictions": predictions, "accuracy": accuracy,
                    "macro_f1": macro_f1,
                })
                for idx, row in enumerate(sample):
                    embedding_rows.append({
                    "representation": representation,
                    "scenario": scenario,
                    "mode": mode,
                    "image_name": row["image_name"],
                    "relative_path": row["relative_path"],
                    "actual_class": CLASSES[int(labels[idx])],
                    "predicted_class": CLASSES[int(predictions[idx])],
                    "predicted_confidence": f"{confidences[idx]:.8f}",
                    "correct": int(labels[idx] == predictions[idx]),
                    "tsne_x": f"{coords[idx, 0]:.8f}",
                    "tsne_y": f"{coords[idx, 1]:.8f}",
                    })
            print(f"  pre-fc 512-D and post-fc logits t-SNE; sample accuracy={accuracy:.4f}, macro_f1={macro_f1:.4f}", flush=True)

    output_csv = output_dir / "embeddings.csv"
    fieldnames = ["representation", "scenario", "mode", "image_name", "relative_path", "actual_class", "predicted_class", "predicted_confidence", "correct", "tsne_x", "tsne_y"]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(embedding_rows)

    colors = plt.get_cmap("tab10", len(CLASSES))
    for representation, panel_set, filename, title in (
        ("pre_fc_512d", panel_results["pre_fc_512d"], "tsne_feature_space.png", "512-D pooled features before the final classifier"),
        ("post_fc_logits_10d", panel_results["post_fc_logits_10d"], "tsne_logits_space.png", "10-D logits after the final classifier"),
    ):
        fig, axes = plt.subplots(3, 2, figsize=(15, 20))
        for ax, result in zip(axes.flat, panel_set):
            coords = result["coordinates"]
            labels = result["labels"]
            predictions = result["predictions"]
            for class_idx, class_name in enumerate(CLASSES):
                mask = labels == class_idx
                ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.66,
                           color=colors(class_idx), linewidths=0, rasterized=True)
            errors = labels != predictions
            ax.scatter(coords[errors, 0], coords[errors, 1], s=25, marker="x",
                       color="#111111", linewidths=0.65, alpha=0.82, rasterized=True)
            display_scenario = "Unbalanced · Weighted CE" if result["scenario"] == "unbalanced_weighted" else result["scenario"].title()
            ax.set_title(f"{display_scenario} · {result['mode']}\nAcc={result['accuracy']:.3f} · Macro-F1={result['macro_f1']:.3f}", fontsize=10, pad=8)
            ax.set_xlabel("t-SNE 1")
            ax.set_ylabel("t-SNE 2")
            ax.set_xticks([])
            ax.set_yticks([])
        legend = [Line2D([0], [0], marker="o", color="w", label=name,
                         markerfacecolor=colors(i), markersize=7) for i, name in enumerate(CLASSES)]
        legend.append(Line2D([0], [0], marker="x", color="#111111", label="Misclassified",
                             linestyle="None", markersize=7))
        fig.suptitle(f"Animals-10 ResNet-18 · t-SNE\n{title}", fontsize=15, y=0.985)
        fig.legend(handles=legend, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.018), fontsize=9)
        fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.075, hspace=0.38, wspace=0.12)
        fig.savefig(output_dir / filename, dpi=220, bbox_inches="tight")
        if representation == "pre_fc_512d":
            fig.savefig(output_dir / "tsne_feature_space.svg", bbox_inches="tight")
        plt.close(fig)

    summary = {
        "source_split": "shared holdout test",
        "stratified_sample_per_class": args.per_class,
        "sample_size": len(sample),
        "classes": CLASSES,
        "seed": args.seed,
        "perplexity": args.perplexity,
        "iterations": args.iterations,
        "representations": {
            "pre_fc_512d": "512-dimensional ResNet-18 avgpool features immediately before fc",
            "post_fc_logits_10d": "10-dimensional class logits immediately after the final fc",
        },
        "embedding_method": "sklearn.manifold.TSNE, fitted independently for each checkpoint and representation",
        "device": str(device),
        "panels": [
            {"representation": representation, "scenario": item["scenario"], "mode": item["mode"],
             "sample_accuracy": item["accuracy"], "sample_macro_f1": item["macro_f1"]}
            for representation, items in panel_results.items() for item in items
        ],
        "caveat": "Each panel has an independently fitted t-SNE coordinate system; compare class mixing and separation patterns, not absolute axes or inter-panel distances.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved t-SNE plot and tables to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
