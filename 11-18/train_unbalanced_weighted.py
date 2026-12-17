"""Train class-weighted cross-entropy models on the unbalanced Animals-10 split only.

The script reuses the fixed split and existing baseline outputs. It trains the
unbalanced/head-only and unbalanced/fine-tune configurations, evaluates both
on the shared validation and holdout-test sets, and exports a three-condition
comparison against Balanced+CE and Unbalanced+CE. It never trains a balanced
model or overwrites the original baseline checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import train_animals10_singlelabel as core


BASE_DIR = Path(__file__).resolve().parent
MODES = ["head-only", "finetune"]
SPLITS = ["validation", "test"]


def make_class_weights(train_dataset, classes: list[str], gamma: float) -> tuple[dict[str, int], dict[str, float]]:
    counts = {name: sum(1 for _, target in train_dataset.samples if target == i) for i, name in enumerate(classes)}
    raw = {name: counts[name] ** (-gamma) for name in classes}
    normalizer = sum(raw.values()) / len(raw)
    weights = {name: raw[name] / normalizer for name in classes}
    return counts, weights


def train_weighted_model(mode: str, split_root: Path, output_dir: Path, classes: list[str],
                         args: argparse.Namespace, device: torch.device, run_seed: int,
                         class_weights: dict[str, float]) -> dict:
    core.seed_everything(run_seed)
    data_root = split_root / "unbalanced_data"
    train_ds = core.AnimalFolderDataset(data_root / "train", classes, training=True)
    val_ds = core.AnimalFolderDataset(data_root / "validation", classes, training=False)
    generator = torch.Generator().manual_seed(run_seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda", generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda")

    model = core.create_model(mode, classes, device)
    weights_tensor = torch.tensor([class_weights[name] for name in classes], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    if mode == "head-only":
        optimizer = torch.optim.AdamW(model.fc.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW([
            {"params": [p for name, p in model.named_parameters() if not name.startswith("fc.")], "lr": args.backbone_lr},
            {"params": model.fc.parameters(), "lr": args.head_lr},
        ], weight_decay=args.weight_decay)

    model_dir = output_dir / mode.replace("-", "_")
    model_dir.mkdir(parents=True, exist_ok=True)
    history_path = model_dir / "history.csv"
    best_loss, best_epoch, wait = float("inf"), 0, 0
    best_val = None
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_weighted_ce", "val_unweighted_ce", "val_accuracy", "val_macro_f1"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            if mode == "head-only":
                model.eval()
                model.fc.train()
            else:
                core.freeze_batchnorm(model)
            running_loss = 0.0
            for images, targets, _, _ in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)
            train_loss = running_loss / len(train_ds)
            # Keep checkpoint selection consistent with the ordinary-CE baselines.
            val_metrics, _, _, _, _ = core.evaluate(model, val_loader, device, classes)
            writer.writerow([epoch, train_loss, val_metrics["loss"], val_metrics["accuracy"], val_metrics["macro_f1"]])
            f.flush()
            print(f"[unbalanced-weighted/{mode}] epoch {epoch:02d}/{args.epochs} "
                  f"train_weighted_ce={train_loss:.4f} val_ce={val_metrics['loss']:.4f} "
                  f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}", flush=True)
            if val_metrics["loss"] < best_loss - 1e-8:
                best_loss, best_epoch, wait, best_val = val_metrics["loss"], epoch, 0, val_metrics
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "mode": mode,
                    "scenario": "unbalanced",
                    "loss_type": "class_weighted_cross_entropy",
                    "class_weights": class_weights,
                    "weight_exponent_gamma": args.gamma,
                    "best_epoch": epoch,
                    "validation_loss": best_loss,
                    "selection_metric": "lowest unweighted validation cross-entropy",
                    "image_size": 224,
                }, model_dir / "best.pt")
            else:
                wait += 1
            if wait >= args.patience:
                print(f"[unbalanced-weighted/{mode}] early stop after epoch {epoch} (patience={args.patience})", flush=True)
                break

    result = {
        "scenario": "unbalanced_weighted",
        "mode": mode,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "validation_at_best": {"loss": best_loss, "accuracy": best_val["accuracy"], "macro_f1": best_val["macro_f1"]},
        "checkpoint": str(model_dir / "best.pt"),
        "history": str(history_path),
    }
    del model
    return result


def export_predictions(output_dir: Path, classes: list[str], records: dict, scores: dict[str, np.ndarray]) -> None:
    for split, split_records in records.items():
        with (output_dir / f"predictions_{split}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "relative_path", "actual_class", "head_only_prediction", "head_only_confidence",
                             "head_only_actual_class_confidence", "head_only_correct", "finetune_prediction", "finetune_confidence",
                             "finetune_actual_class_confidence", "finetune_correct"])
            targets = split_records["targets"]
            for i, (name, relpath) in enumerate(zip(split_records["names"], split_records["relative_paths"])):
                actual = int(targets[i])
                row = [name, relpath, classes[actual]]
                for mode in MODES:
                    probs = scores[split][mode][i]
                    pred = int(probs.argmax())
                    row.extend([classes[pred], float(probs[pred]), float(probs[actual]), int(pred == actual)])
                writer.writerow(row)


def write_three_condition_comparison(results_dir: Path, weighted_metrics: dict) -> None:
    source = results_dir / "comparison.csv"
    destination = results_dir / "comparison_three_conditions.csv"
    fieldnames = ["condition", "mode", "evaluation_set", "images", "accuracy", "macro_precision", "macro_recall",
                  "macro_f1", "weighted_f1", "cross_entropy_loss"]
    with source.open("r", newline="", encoding="utf-8-sig") as f:
        baseline = list(csv.DictReader(f))
    rows = []
    for row in baseline:
        if row["scenario"] == "balanced":
            condition = "Balanced + CE"
        elif row["scenario"] == "unbalanced":
            condition = "Unbalanced + CE"
        else:
            continue
        rows.append({"condition": condition, **{k: row[k] for k in fieldnames if k != "condition"}})
    for split in SPLITS:
        for mode in MODES:
            m = weighted_metrics["unbalanced_weighted"][split][mode]
            rows.append({
                "condition": "Unbalanced + Weighted CE", "mode": mode, "evaluation_set": split,
                "images": str(m["image_count"]), "accuracy": f"{m['accuracy']:.8f}",
                "macro_precision": f"{m['macro_precision']:.8f}", "macro_recall": f"{m['macro_recall']:.8f}",
                "macro_f1": f"{m['macro_f1']:.8f}", "weighted_f1": f"{m['weighted_f1']:.8f}",
                "cross_entropy_loss": f"{m['loss']:.8f}",
            })
    with destination.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    base_pc = results_dir / "per_class_metrics.csv"
    out_pc = results_dir / "per_class_three_conditions.csv"
    with base_pc.open("r", newline="", encoding="utf-8-sig") as f:
        old_rows = [r for r in csv.DictReader(f) if r["scenario"] in {"balanced", "unbalanced"}]
    pc_fields = ["scenario", "mode", "split", "class", "accuracy_ovr", "precision", "recall", "f1", "support", "predicted", "TN", "FP", "FN", "TP"]
    for split in SPLITS:
        for mode in MODES:
            for class_name, m in weighted_metrics["unbalanced_weighted"][split][mode]["per_class"].items():
                old_rows.append({"scenario": "unbalanced_weighted", "mode": mode, "split": split, "class": class_name,
                                 "accuracy_ovr": m["accuracy_ovr"], "precision": m["precision"], "recall": m["recall"],
                                 "f1": m["f1"], "support": m["support"], "predicted": m["predicted"],
                                 "TN": m["tn"], "FP": m["fp"], "FN": m["fn"], "TP": m["tp"]})
    with out_pc.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=pc_fields)
        writer.writeheader()
        writer.writerows(old_rows)

    # Two panels isolate each training strategy; bars compare the three data/loss conditions.
    conditions = ["Balanced + CE", "Unbalanced + CE", "Unbalanced + Weighted CE"]
    modes = MODES
    colors = ["#277da1", "#e76f51", "#43aa8b"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), constrained_layout=True)
    x = np.arange(len(core.discover_classes(results_dir.parent / "raw-img")))
    classes = core.discover_classes(results_dir.parent / "raw-img")
    width = 0.25
    rows_by_key = {(r["scenario"], r["mode"], r["split"], r["class"]): r for r in old_rows}
    for ax, mode in zip(axes, modes):
        for j, (condition, scenario, color) in enumerate(zip(conditions, ["balanced", "unbalanced", "unbalanced_weighted"], colors)):
            vals = [float(rows_by_key[(scenario, mode, "test", class_name)]["recall"]) for class_name in classes]
            ax.bar(x + (j - 1) * width, vals, width, label=condition, color=color)
        ax.set_title(mode)
        ax.set_xticks(x, classes, rotation=35, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Per-class recall on holdout test")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Effect of square-root class weighting on unbalanced training", fontsize=14)
    fig.savefig(results_dir / "per_class_recall_three_conditions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_weighted_history(output_dir: Path, results: list[dict]) -> None:
    """Plot weighted training loss beside the unweighted validation loss."""
    colors = {"head-only": "#277da1", "finetune": "#e76f51"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    panels = [
        ("loss", "Weighted train CE / standard validation CE", ["train_weighted_ce", "val_unweighted_ce"]),
        ("acc", "Validation top-1 accuracy", ["val_accuracy"]),
        ("f1", "Validation Macro F1", ["val_macro_f1"]),
    ]
    for ax, (_, title, columns) in zip(axes, panels):
        for result in results:
            mode = result["mode"]
            with Path(result["history"]).open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            epochs = [int(row["epoch"]) for row in rows]
            for col in columns:
                ax.plot(epochs, [float(row[col]) for row in rows], marker="o", ms=3,
                        color=colors[mode], linestyle="-" if col == "train_weighted_ce" else "--",
                        label=f"{mode} {col.replace('_', ' ')}" if len(columns) > 1 else mode)
            ax.axvline(result["best_epoch"], color=colors[mode], alpha=0.24, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Animals-10 · Unbalanced + Class-Weighted CE", fontsize=14)
    fig.savefig(output_dir / "training_curves_unbalanced_weighted.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train weighted-CE models on unbalanced Animals-10 only")
    parser.add_argument("--raw-root", type=Path, default=BASE_DIR / "raw-img")
    parser.add_argument("--split-root", type=Path, default=BASE_DIR / "animals10_splits")
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "animals10_singlelabel")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.5, help="Exponent in inverse-frequency weights n_c^(-gamma).")
    args = parser.parse_args()

    args.raw_root = args.raw_root.resolve()
    args.split_root = args.split_root.resolve()
    args.results_dir = args.results_dir.resolve()
    if not (args.split_root / "unbalanced_data" / "train").is_dir():
        raise FileNotFoundError("The existing animals10_splits/unbalanced_data/train split is required; create the split first.")
    if not (args.results_dir / "comparison.csv").is_file():
        raise FileNotFoundError("Baseline comparison.csv is required to create the three-condition comparison.")
    classes = core.discover_classes(args.raw_root)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.results_dir / "unbalanced_weighted"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = core.AnimalFolderDataset(args.split_root / "unbalanced_data" / "train", classes, training=False)
    counts, weights = make_class_weights(train_ds, classes, args.gamma)
    with (output_dir / "class_weights.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "train_count", "weight_gamma_0.5"])
        for name in classes:
            writer.writerow([name, counts[name], f"{weights[name]:.8f}"])
    print("Unbalanced train counts and normalized weights:", flush=True)
    for name in classes:
        print(f"  {name}: n={counts[name]}, weight={weights[name]:.4f}", flush=True)

    results = []
    for index, mode in enumerate(MODES):
        # Match the seed offsets of the original unbalanced baseline runs (seed+2, seed+3 in the current training script).
        run_seed = args.seed + 2 + index
        results.append(train_weighted_model(mode, args.split_root, output_dir, classes, args, device, run_seed, weights))

    weighted_metrics = {"unbalanced_weighted": {split: {} for split in SPLITS}}
    scores = {split: {} for split in SPLITS}
    records = {}
    for split in SPLITS:
        ds = core.AnimalFolderDataset(args.split_root / "unbalanced_data" / split, classes, training=False)
        loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
        records[split] = {
            "targets": np.asarray([target for _, target in ds.samples], dtype=np.int64),
            "names": [path.name for path, _ in ds.samples],
            "paths": [str(path) for path, _ in ds.samples],
            "relative_paths": [path.relative_to(args.split_root).as_posix() for path, _ in ds.samples],
        }
        for result in results:
            mode = result["mode"]
            model = core.load_best_model(result, classes, device)
            metrics, probabilities, _, _, _ = core.evaluate(model, loader, device, classes)
            metrics["image_count"] = len(ds)
            weighted_metrics["unbalanced_weighted"][split][mode] = metrics
            scores[split][mode] = probabilities
            del model
            print(f"Weighted unbalanced/{mode} · {split}: n={len(ds)}, accuracy={metrics['accuracy']:.4f}, "
                  f"macro_f1={metrics['macro_f1']:.4f}, macro_recall={metrics['macro_recall']:.4f}", flush=True)

    core.write_comparison(output_dir / "comparison.csv", weighted_metrics)
    core.write_per_class_metrics(output_dir / "per_class_metrics.csv", weighted_metrics)
    for split in SPLITS:
        core.plot_confusions(output_dir, "unbalanced_weighted", split, classes, weighted_metrics["unbalanced_weighted"][split])
        core.save_prediction_csv(output_dir / f"predictions_{split}.csv", classes, records[split], scores[split])
    plot_weighted_history(output_dir, results)
    for split in SPLITS:
        core.save_validation_html(output_dir, "unbalanced_weighted", classes, records[split], scores[split]) if split == "validation" else None
    core.save_test_error_gallery(output_dir, "unbalanced_weighted", classes, records["test"], scores["test"])
    write_three_condition_comparison(args.results_dir, weighted_metrics)

    summary = {
        "training_distribution": "unbalanced only",
        "loss": "CrossEntropyLoss(weight=class_weights)",
        "weight_formula": "w_c = n_c^(-gamma), normalized so the arithmetic mean over classes equals 1",
        "gamma": args.gamma,
        "train_counts": counts,
        "class_weights": weights,
        "checkpoint_selection": "lowest unweighted validation cross-entropy, consistent with baselines",
        "seed": args.seed,
        "device": str(device),
        "results": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved weighted-only results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
