"""Prepare Animals-10 split folders and compare ResNet-18 training strategies.

The script creates one shared 100-image validation set, a balanced 650-image
training pool, and one shared holdout set. It then trains/evaluates four models:
balanced/head-only, balanced/finetune, unbalanced/head-only, unbalanced/finetune.
Split image files are hard links to raw-img so the original dataset is preserved.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


CLASSES_EXPECTED = {
    "butterfly", "cat", "chicken", "cow", "dog",
    "elephant", "horse", "sheep", "spider", "squirrel",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VAL_PER_CLASS = 10
POOL_PER_CLASS = 65
BALANCED_TRAIN_PER_CLASS = 30
# The screenshot's example fixes dog=65, cow=55, cat=10, sheep=10.
# The remaining 160 samples are allocated across the other six classes in
# proportion to their raw folder counts using the largest-remainder method.
UNBALANCED_QUOTAS = {
    "butterfly": 21,
    "cat": 10,
    "chicken": 31,
    "cow": 55,
    "dog": 65,
    "elephant": 15,
    "horse": 26,
    "sheep": 10,
    "spider": 48,
    "squirrel": 19,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_images(class_dir: Path) -> list[Path]:
    return sorted(
        (p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def discover_classes(raw_root: Path) -> list[str]:
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Could not find raw-img folder: {raw_root}")
    classes = sorted(p.name for p in raw_root.iterdir() if p.is_dir())
    if set(classes) != CLASSES_EXPECTED:
        raise ValueError(
            "Expected the ten Animals-10 class folders. "
            f"Expected {sorted(CLASSES_EXPECTED)}, found {classes}."
        )
    return classes


def make_class_dirs(root: Path, classes: list[str]) -> None:
    for class_name in classes:
        (root / class_name).mkdir(parents=True, exist_ok=True)


def hardlink_images(images: list[Path], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for image_path in images:
        target = destination / image_path.name
        if target.exists():
            raise FileExistsError(f"Duplicate filename within class split: {target}")
        os.link(image_path, target)


def create_split_folders(raw_root: Path, split_root: Path, seed: int) -> dict:
    """Create the requested folder datasets without moving raw-img originals."""
    if split_root.exists():
        summary_path = split_root / "split_summary.json"
        if not summary_path.is_file():
            raise FileExistsError(
                f"{split_root} already exists but has no split_summary.json; "
                "inspect it and choose another --split-root rather than overwriting it."
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("seed") != seed:
            raise ValueError(f"Existing split uses seed {summary.get('seed')}; requested seed {seed}.")
        print(f"Reusing existing split folders: {split_root}")
        return summary

    classes = discover_classes(raw_root)
    source_by_class = {name: list_images(raw_root / name) for name in classes}
    source_counts = {name: len(paths) for name, paths in source_by_class.items()}
    for name, paths in source_by_class.items():
        if len(paths) < VAL_PER_CLASS + POOL_PER_CLASS:
            raise ValueError(f"{name} has {len(paths)} images; at least 75 are needed.")
    if sum(UNBALANCED_QUOTAS.values()) != 300 or set(UNBALANCED_QUOTAS) != set(classes):
        raise ValueError("Unbalanced training quotas must cover all classes and sum to 300.")
    if any(q < 0 or q > POOL_PER_CLASS for q in UNBALANCED_QUOTAS.values()):
        raise ValueError("Each unbalanced class quota must be between 0 and 65.")

    stage = split_root.with_name(f".{split_root.name}.building")
    if stage.exists():
        raise FileExistsError(f"Temporary split folder already exists: {stage}")
    stage.mkdir(parents=True)
    try:
        validation: dict[str, list[Path]] = {}
        pool: dict[str, list[Path]] = {}
        test: dict[str, list[Path]] = {}
        rng = random.Random(seed)
        for class_name in classes:
            images = list(source_by_class[class_name])
            rng.shuffle(images)
            validation[class_name] = images[:VAL_PER_CLASS]
            pool[class_name] = images[VAL_PER_CLASS:VAL_PER_CLASS + POOL_PER_CLASS]
            test[class_name] = images[VAL_PER_CLASS + POOL_PER_CLASS:]

        # The shared training pool and its unused remainder are kept for auditing.
        for class_name in classes:
            hardlink_images(pool[class_name], stage / "train_pool" / class_name)

        scenario_splits: dict[str, dict[str, dict[str, list[Path]]]] = {}
        for scenario in ("balanced", "unbalanced"):
            train_rows: dict[str, list[Path]] = {}
            unused_rows: dict[str, list[Path]] = {}
            for class_name in classes:
                quota = BALANCED_TRAIN_PER_CLASS if scenario == "balanced" else UNBALANCED_QUOTAS[class_name]
                train_rows[class_name] = pool[class_name][:quota]
                unused_rows[class_name] = pool[class_name][quota:]

            scenario_splits[scenario] = {
                "train": train_rows,
                "validation": validation,
                "test": test,
                "unused_train_pool": unused_rows,
            }
            for split_name, by_class in scenario_splits[scenario].items():
                for class_name in classes:
                    hardlink_images(by_class[class_name], stage / f"{scenario}_data" / split_name / class_name)

        manifest_path = stage / "split_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "class", "image_name", "source_relative_path", "source_region",
                "balanced_assignment", "unbalanced_assignment",
            ])
            for class_name in classes:
                val_set = set(validation[class_name])
                pool_set = set(pool[class_name])
                test_set = set(test[class_name])
                for image_path in source_by_class[class_name]:
                    if image_path in val_set:
                        region, balanced_assignment, unbalanced_assignment = "validation", "validation", "validation"
                    elif image_path in pool_set:
                        region = "train_pool"
                        balanced_assignment = "train" if image_path in scenario_splits["balanced"]["train"][class_name] else "unused"
                        unbalanced_assignment = "train" if image_path in scenario_splits["unbalanced"]["train"][class_name] else "unused"
                    elif image_path in test_set:
                        region, balanced_assignment, unbalanced_assignment = "holdout_test", "test", "test"
                    else:
                        raise RuntimeError(f"Image not assigned to a partition: {image_path}")
                    writer.writerow([
                        class_name,
                        image_path.name,
                        image_path.relative_to(raw_root).as_posix(),
                        region,
                        balanced_assignment,
                        unbalanced_assignment,
                    ])

        val_counts = {name: len(validation[name]) for name in classes}
        pool_counts = {name: len(pool[name]) for name in classes}
        test_counts = {name: len(test[name]) for name in classes}
        train_counts = {
            scenario: {name: len(scenario_splits[scenario]["train"][name]) for name in classes}
            for scenario in ("balanced", "unbalanced")
        }
        unused_counts = {
            scenario: {name: len(scenario_splits[scenario]["unused_train_pool"][name]) for name in classes}
            for scenario in ("balanced", "unbalanced")
        }
        summary = {
            "seed": seed,
            "classes": classes,
            "raw_root": str(raw_root.resolve()),
            "split_root": str(split_root.resolve()),
            "selection_method": "Seeded per-class shuffle; first 10 validation, next 65 train pool, remaining holdout test.",
            "link_method": "NTFS hard links; raw-img remains unchanged.",
            "source_counts": source_counts,
            "total_images": sum(source_counts.values()),
            "validation_images": sum(val_counts.values()),
            "validation_per_class": val_counts,
            "train_pool_images": sum(pool_counts.values()),
            "train_pool_per_class": pool_counts,
            "holdout_test_images": sum(test_counts.values()),
            "holdout_test_per_class": test_counts,
            "train_images": {scenario: sum(c.values()) for scenario, c in train_counts.items()},
            "train_per_class": train_counts,
            "unused_train_pool_images": {scenario: sum(c.values()) for scenario, c in unused_counts.items()},
            "unused_train_pool_per_class": unused_counts,
            "unbalanced_quota_rule": (
                "dog=65, cow=55, cat=10, sheep=10; the remaining 160 are distributed "
                "proportionally to raw class counts among the other six classes by largest remainder."
            ),
        }
        (stage / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        split_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, split_root)
        print(f"Created split folders: {split_root}")
        return summary
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


class AnimalFolderDataset(Dataset):
    def __init__(self, split_dir: Path, classes: list[str], training: bool):
        self.classes = classes
        self.class_to_idx = {name: idx for idx, name in enumerate(classes)}
        self.samples: list[tuple[Path, int]] = []
        for class_name in classes:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")
            self.samples.extend((path, self.class_to_idx[class_name]) for path in list_images(class_dir))
        if not self.samples:
            raise ValueError(f"No images found in {split_dir}")
        if training:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.78, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                tensor = self.transform(image.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Could not decode image {path}: {exc}") from exc
        return tensor, label, path.name, str(path)


def count_metrics(probabilities: np.ndarray, targets: np.ndarray, classes: list[str], loss: float) -> tuple[dict, np.ndarray]:
    predictions = probabilities.argmax(axis=1).astype(np.int64)
    targets = targets.astype(np.int64)
    n_classes = len(classes)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted_count = confusion.sum(axis=0).astype(np.float64)
    fp = predicted_count - tp
    fn = support - tp
    tn = len(targets) - tp - fp - fn
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    class_accuracy = (tp + tn) / max(len(targets), 1)
    acc = float((predictions == targets).mean())
    metrics = {
        "loss": float(loss),
        "accuracy": acc,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)) if support.sum() else 0.0,
        "per_class": {},
        "confusion_matrix": confusion.tolist(),
    }
    for idx, name in enumerate(classes):
        metrics["per_class"][name] = {
            "support": int(support[idx]),
            "predicted": int(predicted_count[idx]),
            "accuracy_ovr": float(class_accuracy[idx]),
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "tn": int(tn[idx]),
            "fp": int(fp[idx]),
            "fn": int(fn[idx]),
            "tp": int(tp[idx]),
        }
    return metrics, predictions


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, classes: list[str]) -> tuple[dict, np.ndarray, np.ndarray, list[str], list[str]]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    logits_parts, targets_parts, path_parts, name_parts = [], [], [], []
    loss_sum = 0.0
    for batch_index, (images, targets, names, paths) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, targets).item()
        logits_parts.append(logits.cpu())
        targets_parts.append(targets.cpu())
        path_parts.extend(paths)
        name_parts.extend(names)
        if batch_index and batch_index % 100 == 0:
            print(f"Inference progress: {batch_index * loader.batch_size:,}/{len(loader.dataset):,}", flush=True)
    all_logits = torch.cat(logits_parts)
    targets_np = torch.cat(targets_parts).numpy().astype(np.int64)
    probabilities = torch.softmax(all_logits, dim=1).numpy()
    metrics, _ = count_metrics(probabilities, targets_np, classes, loss_sum / len(targets_np))
    return metrics, probabilities, targets_np, name_parts, path_parts


def freeze_batchnorm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def create_model(mode: str, classes: list[str], device: torch.device) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    if mode == "head-only":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True
    else:
        for param in model.parameters():
            param.requires_grad = True
    return model.to(device)


def train_one_model(scenario: str, mode: str, split_root: Path, output_dir: Path,
                    classes: list[str], args: argparse.Namespace, device: torch.device, run_seed: int) -> dict:
    seed_everything(run_seed)
    data_root = split_root / f"{scenario}_data"
    train_ds = AnimalFolderDataset(data_root / "train", classes, training=True)
    val_ds = AnimalFolderDataset(data_root / "validation", classes, training=False)
    generator = torch.Generator().manual_seed(run_seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda", generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")

    model = create_model(mode, classes, device)
    criterion = nn.CrossEntropyLoss()
    if mode == "head-only":
        optimizer = torch.optim.AdamW(model.fc.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW([
            {"params": [p for name, p in model.named_parameters() if not name.startswith("fc.")], "lr": args.backbone_lr},
            {"params": model.fc.parameters(), "lr": args.head_lr},
        ], weight_decay=args.weight_decay)

    model_dir = output_dir / scenario / mode.replace("-", "_")
    model_dir.mkdir(parents=True, exist_ok=True)
    history_path = model_dir / "history.csv"
    best_loss, best_epoch, wait = float("inf"), 0, 0
    best_val_metrics = None
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            if mode == "head-only":
                model.eval()
                model.fc.train()
            else:
                freeze_batchnorm(model)
            running_loss = 0.0
            for images, targets, _, _ in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)
            train_loss = running_loss / len(train_ds)
            val_metrics, _, _, _, _ = evaluate(model, val_loader, device, classes)
            writer.writerow([
                epoch, train_loss, val_metrics["loss"], val_metrics["accuracy"],
                val_metrics["macro_precision"], val_metrics["macro_recall"], val_metrics["macro_f1"],
            ])
            f.flush()
            print(
                f"[{scenario}/{mode}] epoch {epoch:02d}/{args.epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}",
                flush=True,
            )
            if val_metrics["loss"] < best_loss - 1e-8:
                best_loss, best_epoch, wait = val_metrics["loss"], epoch, 0
                best_val_metrics = val_metrics
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "mode": mode,
                    "scenario": scenario,
                    "best_epoch": epoch,
                    "validation_loss": best_loss,
                    "selection_metric": "lowest_mean_validation_cross_entropy",
                    "image_size": 224,
                }, model_dir / "best.pt")
            else:
                wait += 1
            if wait >= args.patience:
                print(f"[{scenario}/{mode}] early stop after epoch {epoch} (patience={args.patience})", flush=True)
                break

    checkpoint = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    best_eval = {
        "scenario": scenario,
        "mode": mode,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "validation_at_best": best_val_metrics,
        "checkpoint": str(model_dir / "best.pt"),
        "history": str(history_path),
    }
    del model, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_eval


def load_best_model(result: dict, classes: list[str], device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    payload = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device).eval()


def write_per_class_metrics(path: Path, all_metrics: dict) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "mode", "split", "class", "accuracy_ovr", "precision", "recall", "f1", "support", "predicted", "TN", "FP", "FN", "TP"])
        for scenario, splits in all_metrics.items():
            for split, modes in splits.items():
                for mode, metrics in modes.items():
                    for class_name, row in metrics["per_class"].items():
                        writer.writerow([scenario, mode, split, class_name, row["accuracy_ovr"], row["precision"], row["recall"], row["f1"], row["support"], row["predicted"], row["tn"], row["fp"], row["fn"], row["tp"]])


def write_comparison(path: Path, all_metrics: dict) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "mode", "evaluation_set", "images", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "cross_entropy_loss"])
        for scenario, splits in all_metrics.items():
            for split, modes in splits.items():
                for mode, metrics in modes.items():
                    writer.writerow([scenario, mode, split, metrics["image_count"], metrics["accuracy"], metrics["macro_precision"], metrics["macro_recall"], metrics["macro_f1"], metrics["weighted_f1"], metrics["loss"]])


def save_prediction_csv(path: Path, classes: list[str], records_by_split: dict, scores_by_mode: dict) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_name", "relative_path", "actual_class",
            "head_only_prediction", "head_only_confidence", "head_only_actual_class_confidence", "head_only_correct",
            "finetune_prediction", "finetune_confidence", "finetune_actual_class_confidence", "finetune_correct",
        ])
        target = records_by_split["targets"]
        for i, (name, relative_path) in enumerate(zip(records_by_split["names"], records_by_split["relative_paths"])):
            true_idx = int(target[i])
            row = [name, relative_path, classes[true_idx]]
            for mode in ("head-only", "finetune"):
                probs = scores_by_mode[mode][i]
                pred_idx = int(np.argmax(probs))
                row += [classes[pred_idx], float(probs[pred_idx]), float(probs[true_idx]), int(pred_idx == true_idx)]
            writer.writerow(row)


def safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def make_thumbnail(source: str, output_dir: Path, class_name: str) -> str:
    thumb_dir = output_dir / "qualitative_images"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source)
    dest = thumb_dir / f"{safe_slug(class_name)}__{safe_slug(src.stem)}.jpg"
    if not dest.exists():
        with Image.open(src) as image:
            image = image.convert("RGB")
            image.thumbnail((240, 180))
            image.save(dest, "JPEG", quality=84, optimize=True)
    return f"qualitative_images/{dest.name}"


def save_validation_html(output_dir: Path, scenario: str, classes: list[str], records: dict, scores: dict) -> None:
    rows = []
    targets = records["targets"]
    for i, (name, source) in enumerate(zip(records["names"], records["paths"])):
        true_name = classes[int(targets[i])]
        thumb = html.escape(make_thumbnail(source, output_dir, true_name), quote=True)
        cells = [f"<td>{html.escape(name)}</td>", f"<td><img src='{thumb}' class='thumb'></td>", f"<td>{true_name}</td>"]
        for mode in ("head-only", "finetune"):
            probs = scores[mode][i]
            pred = int(probs.argmax())
            correct = pred == int(targets[i])
            cells.append(f"<td class='{('ok' if correct else 'bad')}'>{classes[pred]} ({probs[pred]:.3f})</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    doc = f"""<!doctype html><html lang='vi'><meta charset='utf-8'><title>{scenario} validation predictions</title>
<style>body{{font:14px Segoe UI,Arial;margin:24px;color:#17202a}}table{{border-collapse:collapse}}th,td{{padding:7px;border:1px solid #ccd3da;text-align:center}}thead{{position:sticky;top:0;background:#eef3f7}}tbody tr:nth-child(even){{background:#f7f9fb}}.thumb{{width:120px;height:90px;object-fit:contain}}.ok{{color:#137333}}.bad{{color:#b3261e;font-weight:700}}</style>
<h1>{scenario.title()} · Validation ({len(rows)} ảnh)</h1><p>Top-1 prediction; số trong ngoặc là softmax confidence. Lớp thật được đọc từ tên folder.</p>
<table><thead><tr><th>File</th><th>Ảnh</th><th>Nhãn thật</th><th>Head-only</th><th>Fine-tune</th></tr></thead><tbody>{''.join(rows)}</tbody></table></html>"""
    (output_dir / f"validation_predictions_{scenario}.html").write_text(doc, encoding="utf-8")


def error_note(true_name: str, pred_name: str, pred_score: float, true_score: float) -> str:
    margin = pred_score - true_score
    if pred_score < 0.40:
        return "Top-1 confidence thấp; model còn do dự giữa các lớp."
    if margin < 0.10:
        return f"Hai lớp gần nhau về confidence (margin {margin:.2f}); có thể là trường hợp khó phân biệt."
    return f"Model nghiêng rõ về {pred_name} trong khi nhãn folder là {true_name}; cần kiểm tra ảnh và nhãn gốc."


def save_test_error_gallery(output_dir: Path, scenario: str, classes: list[str], records: dict, scores: dict) -> int:
    targets = records["targets"]
    examples = []
    for mode in ("head-only", "finetune"):
        probs = scores[mode]
        preds = probs.argmax(axis=1)
        for class_idx, class_name in enumerate(classes):
            errors = np.where((targets == class_idx) & (preds != class_idx))[0]
            errors = sorted(errors.tolist(), key=lambda i: float(probs[i, preds[i]]), reverse=True)[:3]
            correct = np.where((targets == class_idx) & (preds == class_idx))[0]
            correct = sorted(correct.tolist(), key=lambda i: float(probs[i, class_idx]), reverse=True)[:1]
            for kind, indices in (("misclassified", errors), ("correct", correct)):
                for i in indices:
                    pred_idx = int(preds[i])
                    pred_score = float(probs[i, pred_idx])
                    true_score = float(probs[i, int(targets[i])])
                    examples.append({
                        "mode": mode,
                        "kind": kind,
                        "index": int(i),
                        "true": class_name,
                        "pred": classes[pred_idx],
                        "pred_score": pred_score,
                        "true_score": true_score,
                        "note": "Đúng theo nhãn folder." if kind == "correct" else error_note(class_name, classes[pred_idx], pred_score, true_score),
                    })
    rows = []
    csv_path = output_dir / f"test_error_examples_{scenario}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "mode", "case", "image_name", "actual", "predicted", "predicted_confidence", "actual_class_confidence", "note"])
        for ex in examples:
            idx = ex["index"]
            name, source = records["names"][idx], records["paths"][idx]
            thumb = html.escape(make_thumbnail(source, output_dir, ex["true"]), quote=True)
            writer.writerow([scenario, ex["mode"], ex["kind"], name, ex["true"], ex["pred"], f"{ex['pred_score']:.4f}", f"{ex['true_score']:.4f}", ex["note"]])
            rows.append(
                f"<tr><td>{ex['mode']}</td><td>{ex['kind']}</td><td><img class='thumb' src='{thumb}'></td>"
                f"<td>{html.escape(name)}</td><td>{ex['true']}</td><td>{ex['pred']}</td>"
                f"<td>{ex['pred_score']:.3f}</td><td>{ex['true_score']:.3f}</td><td>{html.escape(ex['note'])}</td></tr>"
            )
    doc = f"""<!doctype html><html lang='vi'><meta charset='utf-8'><title>{scenario} test error gallery</title>
<style>body{{font:14px Segoe UI,Arial;margin:24px;color:#17202a}}table{{border-collapse:collapse}}th,td{{padding:7px;border:1px solid #ccd3da;vertical-align:middle}}thead{{position:sticky;top:0;background:#eef3f7}}tbody tr:nth-child(even){{background:#f7f9fb}}.thumb{{width:150px;height:110px;object-fit:contain}}</style>
<h1>{scenario.title()} · Test examples ({len(examples)} hàng minh họa)</h1><p>Chọn tối đa ba lỗi confidence cao và một dự đoán đúng mỗi lớp/mô hình. “Possible note” chỉ là gợi ý dựa vào confidence và chênh lệch điểm, không xác định nguyên nhân thật.</p>
<table><thead><tr><th>Model</th><th>Case</th><th>Ảnh</th><th>File</th><th>Nhãn thật</th><th>Dự đoán</th><th>Score dự đoán</th><th>Score lớp thật</th><th>Ghi chú</th></tr></thead><tbody>{''.join(rows)}</tbody></table></html>"""
    (output_dir / f"test_error_gallery_{scenario}.html").write_text(doc, encoding="utf-8")
    return len(examples)


def plot_history(output_dir: Path, scenario: str, results: list[dict]) -> None:
    colors = {"head-only": "#277da1", "finetune": "#e76f51"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    panels = [
        ("loss", "Cross-entropy loss", ["train_loss", "val_loss"]),
        ("acc", "Validation top-1 accuracy", ["val_accuracy"]),
        ("f1", "Validation Macro F1", ["val_macro_f1"]),
    ]
    for ax, (_, title, columns) in zip(axes, panels):
        for result in results:
            mode = result["mode"]
            path = Path(result["history"])
            with path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            epochs = [int(row["epoch"]) for row in rows]
            for col in columns:
                ax.plot(epochs, [float(row[col]) for row in rows], marker="o", ms=3,
                        color=colors[mode], linestyle="-" if col == "train_loss" else "--",
                        label=f"{mode} {col.replace('_', ' ')}" if len(columns) > 1 else mode)
            ax.axvline(result["best_epoch"], color=colors[mode], alpha=0.24, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Animals-10 · {scenario.title()} training", fontsize=14)
    fig.savefig(output_dir / f"training_curves_{scenario}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(output_dir: Path, scenario: str, split: str, classes: list[str], metrics_by_mode: dict) -> None:
    modes = ("head-only", "finetune")
    max_count = max(int(np.max(metrics_by_mode[m]["confusion_matrix"])) for m in modes)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    for ax, mode in zip(axes, modes):
        matrix = np.asarray(metrics_by_mode[mode]["confusion_matrix"])
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, max_count))
        for y in range(len(classes)):
            for x in range(len(classes)):
                ax.text(x, y, str(matrix[y, x]), ha="center", va="center", fontsize=7,
                        color="white" if matrix[y, x] > max_count * 0.55 else "#17202a")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(mode)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Image count")
    fig.suptitle(f"{scenario.title()} · {split.title()} confusion matrix", fontsize=14)
    fig.savefig(output_dir / f"confusion_matrix_{scenario}_{split}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_test_class_f1(output_dir: Path, classes: list[str], all_metrics: dict) -> None:
    x = np.arange(len(classes))
    width = 0.19
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    series = [
        ("balanced/head-only", "balanced", "head-only", "#277da1"),
        ("balanced/finetune", "balanced", "finetune", "#70a9c0"),
        ("unbalanced/head-only", "unbalanced", "head-only", "#e76f51"),
        ("unbalanced/finetune", "unbalanced", "finetune", "#f4a261"),
    ]
    for offset, (label, scenario, mode, color) in zip((-1.5, -0.5, 0.5, 1.5), series):
        values = [all_metrics[scenario]["test"][mode]["per_class"][name]["f1"] for name in classes]
        ax.bar(x + offset * width, values, width, label=label, color=color)
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Per-class F1")
    ax.set_title("Animals-10 holdout · Per-class F1 at top-1 prediction")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2)
    fig.savefig(output_dir / "per_class_f1_test.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_report(output_dir: Path, classes: list[str], split_summary: dict, results: list[dict], all_metrics: dict, examples: dict, device: str) -> None:
    comparison_rows = []
    for scenario in ("balanced", "unbalanced"):
        for mode in ("head-only", "finetune"):
            for split in ("validation", "test"):
                m = all_metrics[scenario][split][mode]
                comparison_rows.append(f"| {scenario.title()} | {mode} | {split.title()} ({m['image_count']:,}) | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['loss']:.4f} |")
    class_rows = []
    for scenario in ("balanced", "unbalanced"):
        for mode in ("head-only", "finetune"):
            metrics = all_metrics[scenario]["test"][mode]
            for name in classes:
                c = metrics["per_class"][name]
                class_rows.append(f"| {scenario.title()} | {mode} | {name} | {c['accuracy_ovr']:.4f} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['support']} | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} |")
    best_rows = []
    for r in results:
        val = all_metrics[r["scenario"]]["validation"][r["mode"]]
        test = all_metrics[r["scenario"]]["test"][r["mode"]]
        best_rows.append(f"| {r['scenario'].title()} | {r['mode']} | {r['best_epoch']} | {r['best_validation_loss']:.4f} | {val['accuracy']:.4f} | {val['macro_f1']:.4f} | {test['accuracy']:.4f} | {test['macro_f1']:.4f} |")
    train_counts = split_summary["train_per_class"]
    val_counts = split_summary["validation_per_class"]
    test_counts = split_summary["holdout_test_per_class"]
    count_rows = [f"| {name} | {train_counts['balanced'][name]} | {train_counts['unbalanced'][name]} | {val_counts[name]} | {test_counts[name]} |" for name in classes]
    by_scenario_notes = []
    for scenario in ("balanced", "unbalanced"):
        head = all_metrics[scenario]["test"]["head-only"]
        fine = all_metrics[scenario]["test"]["finetune"]
        lead_mode = "head-only" if head["macro_f1"] >= fine["macro_f1"] else "finetune"
        lead = max(head["macro_f1"], fine["macro_f1"])
        other = min(head["macro_f1"], fine["macro_f1"])
        by_scenario_notes.append(f"- Trên tập **{scenario}**, {lead_mode} có test Macro-F1 cao hơn ({lead:.4f} so với {other:.4f}).")
    balanced_best = max(all_metrics["balanced"]["test"][m]["macro_f1"] for m in ("head-only", "finetune"))
    unbalanced_best = max(all_metrics["unbalanced"]["test"][m]["macro_f1"] for m in ("head-only", "finetune"))
    imbalance_gap = balanced_best - unbalanced_best
    text = f"""# Báo cáo thí nghiệm: Animals-10 · phân loại một nhãn

## Tóm tắt

Thí nghiệm phân loại mỗi ảnh vào đúng một trong 10 lớp: {', '.join(classes)}. So sánh hai phân phối train (balanced/unbalanced) và hai chiến lược ResNet-18 (head-only/fine-tune). Validation 100 ảnh và holdout test {split_summary['holdout_test_images']:,} ảnh được dùng chung giữa hai phân phối train; checkpoint được chọn theo cross-entropy validation thấp nhất.

## Cách chia dữ liệu

`raw-img` có {split_summary['total_images']:,} ảnh. Với mỗi lớp, dùng seed {split_summary['seed']} để trộn danh sách: 10 ảnh đầu vào validation, 65 ảnh kế tiếp vào train pool, toàn bộ ảnh còn lại vào holdout test. Do đó validation có 10 ảnh/lớp, train pool có 65 ảnh/lớp, holdout test có {split_summary['holdout_test_images']:,} ảnh. Train pool còn dư 350 ảnh trong từng case; phần dư không đưa vào test.

| Lớp | Train balanced | Train unbalanced | Validation | Holdout test |
|:---|---:|---:|---:|---:|
{chr(10).join(count_rows)}

Quota unbalanced theo sơ đồ: dog=65, cow=55, cat=10, sheep=10; 160 ảnh còn lại chia theo tỉ trọng số ảnh gốc giữa sáu lớp còn lại bằng largest-remainder. Vector train thực tế được liệt kê ở trên và trong `split_summary.json`.

Các folder trong `animals10_splits` chứa file hard link tới `raw-img`, nên raw gốc không bị di chuyển và không tạo bản sao ảnh đầy đủ trên đĩa. Folder tổ chức theo `balanced_data/{{train,validation,test}}/<class>` và tương tự với `unbalanced_data`.

## Cấu hình huấn luyện

- Backbone: Torchvision ResNet-18, pretrained ImageNet-1K V1; thay FC thành 10 logits.
- Input 224×224; loss `CrossEntropyLoss`; optimizer AdamW.
- Head-only: đóng băng backbone, học FC với LR 1e-3.
- Fine-tune: backbone LR 1e-5, FC LR 1e-3; BatchNorm running statistics được giữ cố định.
- Batch size {split_summary['training_config']['batch_size']}; tối đa {split_summary['training_config']['epochs']} epoch; early-stopping patience {split_summary['training_config']['patience']}.
- Thiết bị: {device}. Checkpoint tốt nhất là epoch có validation cross-entropy thấp nhất.
- Không dùng class weighting hay weighted sampler; phân phối train là biến số được so sánh.

## Metric

- **Accuracy (top-1):** số ảnh dự đoán đúng / tổng số ảnh.
- **Macro precision, macro recall, macro F1:** tính từng metric theo lớp rồi lấy trung bình đều 10 lớp.
- **Weighted F1:** trung bình F1 theo số ảnh thật của từng lớp.
- **Per-class accuracy:** one-vs-rest accuracy `(TP+TN)/N`; bảng cũng có precision/recall/F1 và support cho từng lớp.
- **Confusion matrix:** 10×10; hàng là nhãn thật, cột là nhãn dự đoán.

## Bảng so sánh tổng hợp

| Train distribution | Strategy | Evaluation set | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Cross-entropy |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
{chr(10).join(comparison_rows)}

## Checkpoint được chọn

| Distribution | Strategy | Best epoch | Lowest validation loss | Val accuracy | Val Macro-F1 | Test accuracy | Test Macro-F1 |
|:---|:---|---:|---:|---:|---:|---:|---:|
{chr(10).join(best_rows)}

## Kết quả theo lớp trên holdout test

| Distribution | Strategy | Class | OVR accuracy | Precision | Recall | F1 | Support | TN | FP | FN | TP |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(class_rows)}

## Đồ thị và confusion matrix

![Balanced loss, accuracy and Macro-F1](training_curves_balanced.png)

![Unbalanced loss, accuracy and Macro-F1](training_curves_unbalanced.png)

![Balanced validation confusion](confusion_matrix_balanced_validation.png)

![Balanced test confusion](confusion_matrix_balanced_test.png)

![Unbalanced validation confusion](confusion_matrix_unbalanced_validation.png)

![Unbalanced test confusion](confusion_matrix_unbalanced_test.png)

![Per-class test F1 comparison](per_class_f1_test.png)

## Kết luận

{chr(10).join(by_scenario_notes)}
- Macro-F1 tốt nhất trong case balanced là {balanced_best:.4f}; trong case unbalanced là {unbalanced_best:.4f}; chênh lệch balanced − unbalanced = {imbalance_gap:.4f}.
- Đây là kết quả của một seed/split và checkpoint chọn theo validation loss. Validation chỉ 100 ảnh; nên lặp nhiều seed trước khi khẳng định xu hướng.

## Xem ảnh dự đoán và lỗi

- [Validation predictions · balanced](validation_predictions_balanced.html)
- [Validation predictions · unbalanced](validation_predictions_unbalanced.html)
- [Test error gallery · balanced](test_error_gallery_balanced.html)
- [Test error gallery · unbalanced](test_error_gallery_unbalanced.html)

Gallery test chọn tối đa ba lỗi confidence cao và một ví dụ đúng cho mỗi lớp/mô hình. Ghi chú lỗi là heuristic dựa trên xác suất và dự đoán lớp; đây không phải giải thích nhân quả của mô hình. Hãy kiểm tra ảnh và nhãn gốc trước khi kết luận tại sao ảnh bị phân loại sai.

## Files

- `comparison.csv`: 8 dòng so sánh 2 phân phối × 2 cách train × 2 tập đánh giá.
- `per_class_metrics.csv`: Accuracy one-vs-rest, precision, recall, F1, support và TN/FP/FN/TP mỗi lớp.
- `predictions_balanced_validation.csv`, `predictions_balanced_test.csv` và file tương ứng cho unbalanced: kết quả dự đoán từng ảnh.
- `split_manifest.csv`, `split_summary.json`: kiểm toán split và số lượng theo lớp.
- `balanced/` và `unbalanced/`: lịch sử epoch, checkpoint tốt nhất của mỗi cách train.
- `REPORT.md`: báo cáo này; `README.md`: hướng dẫn chạy.

## Hạn chế

Hai test/validation giống hệt nhau giữa balanced và unbalanced để so sánh công bằng. Tuy vậy, ảnh test giữ phân phối gốc của Animals-10, còn train pool chỉ 65 ảnh/lớp. Kết quả trên một lần chia chưa đại diện cho mọi lần khởi tạo. Accuracy có thể bị chi phối bởi lớp lớn trong test, nên cần đọc cùng Macro-F1 và per-class table.
"""
    (output_dir / "REPORT.md").write_text(text, encoding="utf-8")


def write_readme(output_dir: Path, split_root: Path, split_summary: dict, results: list[dict], all_metrics: dict, device: str, args: argparse.Namespace) -> None:
    lines = [
        "# Animals-10 · ResNet-18 single-label classification", "",
        "Compare balanced and unbalanced training sets with head-only and full fine-tuning. Every image has one folder-derived label from the ten Animals-10 classes.", "",
        f"- Dataset: {split_summary['total_images']:,} images; validation: {split_summary['validation_images']} (10/class); holdout test: {split_summary['holdout_test_images']:,}.",
        f"- Train: 300 images per scenario; balanced is 30/class, unbalanced follows the stated quota vector in [REPORT.md](REPORT.md).",
        f"- Backbone: ResNet-18 ImageNet-1K V1; checkpoint selection: lowest validation cross-entropy; device: {device}.", "",
        "## Main results", "",
        "| Distribution | Training mode | Split | Images | Accuracy | Macro-F1 | Weighted F1 |", "|:---|:---|:---|---:|---:|---:|---:|",
    ]
    for scenario in ("balanced", "unbalanced"):
        for mode in ("head-only", "finetune"):
            for split in ("validation", "test"):
                m = all_metrics[scenario][split][mode]
                lines.append(f"| {scenario.title()} | {mode} | {split.title()} | {m['image_count']:,} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |")
    lines += [
        "", "## Results and visuals", "",
        "- [Detailed report, per-class metrics and conclusions](REPORT.md)",
        "- [Full comparison table](comparison.csv)",
        "- [Per-class metrics and confusion counts](per_class_metrics.csv)",
        "- [Balanced test confusion matrix](confusion_matrix_balanced_test.png)",
        "- [Unbalanced test confusion matrix](confusion_matrix_unbalanced_test.png)",
        "- [Per-class test F1 chart](per_class_f1_test.png)",
        "- [Test error galleries](test_error_gallery_balanced.html) · [unbalanced](test_error_gallery_unbalanced.html)",
        "", "## Reproduce", "",
        "Run from the `11-18` directory after installing `requirements.txt` in the project environment:", "",
        "```powershell",
        "python train_animals10_singlelabel.py `",
        '  --raw-root ".\\11-18\\raw-img" `',
        '  --split-root ".\\11-18\\animals10_splits" `',
        '  --output-dir ".\\runs\\animals10_singlelabel" `',
        f"  --seed {args.seed} --epochs {args.epochs} --patience {args.patience}",
        "```", "",
        "Split folders are hard links to `raw-img`; they do not move or rewrite the source photos. Do not edit a linked image in place, because a hard link shares the same file content with the original.",
        "",
        "Threshold-free AP/mAP are not used here. This is single-label classification: report top-1 accuracy, macro-F1, per-class precision/recall/F1 and a 10×10 confusion matrix.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Animals-10 balanced/unbalanced ResNet-18 classification experiment")
    parser.add_argument("--raw-root", type=Path, default=Path("11-18/raw-img"))
    parser.add_argument("--split-root", type=Path, default=Path("11-18/animals10_splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/animals10_singlelabel"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--prepare-only", action="store_true", help="Create split folders, then exit without training.")
    parser.add_argument("--overwrite-output", action="store_true", help="Reuse/overwrite the output folder. Existing split folders are always preserved.")
    args = parser.parse_args()

    args.raw_root = args.raw_root.expanduser().resolve()
    args.split_root = args.split_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    classes = discover_classes(args.raw_root)
    split_summary = create_split_folders(args.raw_root, args.split_root, args.seed)
    print(f"Classes: {', '.join(classes)}", flush=True)
    print(f"Raw images: {split_summary['total_images']:,}; validation={split_summary['validation_images']}; train pool={split_summary['train_pool_images']}; holdout={split_summary['holdout_test_images']:,}", flush=True)
    print("Balanced training counts: " + ", ".join(f"{c}={split_summary['train_per_class']['balanced'][c]}" for c in classes), flush=True)
    print("Unbalanced training counts: " + ", ".join(f"{c}={split_summary['train_per_class']['unbalanced'][c]}" for c in classes), flush=True)
    if args.prepare_only:
        print(f"Split preparation complete: {args.split_root}", flush=True)
        return

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite_output:
        raise FileExistsError(f"Output folder already contains files: {args.output_dir}; choose another --output-dir or pass --overwrite-output.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 4
    torch.set_num_threads(max(1, min(8, threads)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; Torch threads: {torch.get_num_threads()}", flush=True)

    results = []
    run_index = 0
    for scenario in ("balanced", "unbalanced"):
        for mode in ("head-only", "finetune"):
            results.append(train_one_model(scenario, mode, args.split_root, args.output_dir,
                                           classes, args, device, args.seed + run_index))
            run_index += 1

    all_metrics: dict[str, dict[str, dict[str, dict]]] = {
        scenario: {"validation": {}, "test": {}} for scenario in ("balanced", "unbalanced")
    }
    score_store: dict[str, dict[str, dict[str, np.ndarray]]] = {
        scenario: {"validation": {}, "test": {}} for scenario in ("balanced", "unbalanced")
    }
    records_store: dict[str, dict[str, dict]] = {scenario: {} for scenario in ("balanced", "unbalanced")}
    for scenario in ("balanced", "unbalanced"):
        for split in ("validation", "test"):
            ds = AnimalFolderDataset(args.split_root / f"{scenario}_data" / split, classes, training=False)
            loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False,
                                num_workers=args.workers, pin_memory=device.type == "cuda")
            # Dataset labels and file ordering are shared between the two models.
            records_store[scenario][split] = {
                "targets": np.asarray([target for _, target in ds.samples], dtype=np.int64),
                "names": [path.name for path, _ in ds.samples],
                "paths": [str(path) for path, _ in ds.samples],
                "relative_paths": [path.relative_to(args.split_root).as_posix() for path, _ in ds.samples],
            }
            for mode in ("head-only", "finetune"):
                result = next(r for r in results if r["scenario"] == scenario and r["mode"] == mode)
                model = load_best_model(result, classes, device)
                metrics, probs, targets, names, paths = evaluate(model, loader, device, classes)
                metrics["image_count"] = len(targets)
                all_metrics[scenario][split][mode] = metrics
                score_store[scenario][split][mode] = probs
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"Evaluated {scenario}/{mode} on {split}: n={len(targets)} accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}", flush=True)

    # Export comparisons, class metrics, predictions, graphs and human-review galleries.
    write_comparison(args.output_dir / "comparison.csv", all_metrics)
    write_per_class_metrics(args.output_dir / "per_class_metrics.csv", all_metrics)
    for scenario in ("balanced", "unbalanced"):
        plot_history(args.output_dir, scenario, [r for r in results if r["scenario"] == scenario])
        for split in ("validation", "test"):
            plot_confusions(args.output_dir, scenario, split, classes, all_metrics[scenario][split])
            save_prediction_csv(
                args.output_dir / f"predictions_{scenario}_{split}.csv",
                classes,
                records_store[scenario][split],
                score_store[scenario][split],
            )
        save_validation_html(args.output_dir, scenario, classes,
                             records_store[scenario]["validation"], score_store[scenario]["validation"])
        examples_count = save_test_error_gallery(args.output_dir, scenario, classes,
                                                 records_store[scenario]["test"], score_store[scenario]["test"])
        print(f"Created {scenario} visual reports ({examples_count} selected test examples).", flush=True)
    plot_test_class_f1(args.output_dir, classes, all_metrics)

    portable_results = []
    for result in results:
        item = dict(result)
        item["checkpoint"] = Path(result["checkpoint"]).relative_to(args.output_dir.parent).as_posix()
        item["history"] = Path(result["history"]).relative_to(args.output_dir.parent).as_posix()
        portable_results.append(item)
    config = {
        "seed": args.seed,
        "device": str(device),
        "classes": classes,
        "split_summary": split_summary,
        "training_config": {
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr,
            "weight_decay": args.weight_decay,
            "loss": "CrossEntropyLoss",
            "checkpoint_selection": "lowest mean validation cross-entropy",
        },
        "training_results": portable_results,
        "metrics": all_metrics,
    }
    # Keep absolute local data paths out of the summary shared with GitHub.
    config["split_summary"].pop("raw_root", None)
    config["split_summary"].pop("split_root", None)
    (args.output_dir / "summary.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    report_summary = dict(split_summary)
    report_summary["training_config"] = config["training_config"]
    generate_report(args.output_dir, classes, report_summary, results, all_metrics, {}, str(device))
    write_readme(args.output_dir, args.split_root, split_summary, results, all_metrics, str(device), args)
    print(f"Complete. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
