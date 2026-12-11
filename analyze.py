"""Summarize saved predictions and generate the figures used in the report."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from experiment import CLASSES, MAGNITUDES, OFFSETS, ROOT, VARIANTS, download_data, read_split, translate


NAMES = ("MLP", "MLP + 平移增强", "CNN", "CNN + 平移增强")
COLORS = ("#9d583f", "#bf7a17", "#4a6596", "#0b766a")
INK = "#182833"
MUTED = "#46616e"


def read_results(directory):
    metadata = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    with np.load(directory / "predictions.npz") as data:
        predictions = data["predictions"]
        labels = data["test_labels"]
        energy = data["energy_kept"]
        offsets = data["offsets"]
    expected = (len(VARIANTS), len(metadata["seeds"]), len(OFFSETS), 10000)
    if predictions.shape != expected or not np.array_equal(offsets, OFFSETS):
        raise ValueError("Prediction dimensions or offset ordering do not match the experiment")
    if labels.shape != (10000,) or energy.shape != expected[2:]:
        raise ValueError("Invalid label or energy dimensions")
    groups = [np.flatnonzero(np.abs(offsets).max(1) == radius) for radius in MAGNITUDES]
    return metadata, predictions, labels, energy, groups


def summarize(predictions, labels, energy, groups):
    correct = predictions == labels
    by_direction = correct.mean(axis=3)
    per_run = np.stack([by_direction[:, :, indices].mean(axis=2) for indices in groups], axis=2)
    mean = per_run.mean(1) * 100
    sd = per_run.std(1, ddof=1) * 100 if per_run.shape[1] > 1 else np.zeros_like(mean)
    directional_means = by_direction.mean(axis=1) * 100
    idx4 = groups[MAGNITUDES.index(4)]
    recall = np.stack([correct[:, :, idx4, :][..., labels == category].mean((1, 2, 3))
                       for category in range(len(CLASSES))], axis=1) * 100
    pairs = labels[None, None, :] * len(CLASSES) + predictions[3][:, idx4, :]
    confusion = np.bincount(pairs.ravel(), minlength=len(CLASSES)**2).reshape(len(CLASSES), len(CLASSES))
    confusion_rate = confusion / confusion.sum(axis=1, keepdims=True) * 100
    cases = example_cases(predictions, labels, energy, idx4)
    return {
        "accuracy_mean": mean.tolist(), "accuracy_sd": sd.tolist(),
        "accuracy_by_seed": (per_run * 100).tolist(),
        "accuracy_by_direction": directional_means.tolist(),
        "recall_at_4": recall.tolist(), "cnn_aug_confusion_at_4": confusion_rate.tolist(),
        "mean_ink_retained": [float(energy[idx].mean() * 100) for idx in groups],
        "cases": cases,
    }


def example_cases(pred, labels, energy, offsets):
    """Select the first qualifying test sample at each fixed offset and seed."""
    cases = []
    fixed_offsets = ((4, 4), (4, -4))
    for position, case in enumerate(("repair", "remaining")):
        offset = OFFSETS.index(fixed_offsets[position])
        if offset not in offsets:
            raise ValueError("Example offset must belong to the 4-pixel evaluation")
        same_clean = (pred[2, 0, 0] == labels) & (pred[3, 0, 0] == labels)
        cnn_wrong = pred[2, 0, offset] != labels
        aug_correct = pred[3, 0, offset] == labels
        valid = same_clean & cnn_wrong & (aug_correct if case == "repair" else ~aug_correct)
        if case == "remaining":
            valid &= energy[offset] >= 0.9
        indices = np.flatnonzero(valid)
        if not len(indices):
            raise ValueError(f"No qualifying {case} example")
        image_id = int(indices[0])
        cases.append({"case": case, "image_id": image_id, "offset": list(fixed_offsets[position]),
                      "label": int(labels[image_id]), "cn": int(pred[2, 0, offset, image_id]),
                      "ca": int(pred[3, 0, offset, image_id]),
                      "ink_kept": float(energy[offset, image_id] * 100)})
    return cases


def save_csv(directory, summary, seeds):
    with (directory / "accuracy.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "augmentation", "max_shift_px", "mean_percent", "sd_percent",
                         *[f"seed_{seed}_percent" for seed in seeds]])
        for arm, (name, augmentation) in enumerate(VARIANTS):
            for column, radius in enumerate(MAGNITUDES):
                runs = [row[column] for row in summary["accuracy_by_seed"][arm]]
                writer.writerow([name, int(augmentation), radius,
                                 f"{summary['accuracy_mean'][arm][column]:.6f}",
                                 f"{summary['accuracy_sd'][arm][column]:.6f}",
                                 *[f"{accuracy:.6f}" for accuracy in runs]])
    predictions = np.array(summary["accuracy_by_direction"])
    with (directory / "directions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dy_px", "dx_px", "mlp_percent", "mlp_aug_percent", "cnn_percent", "cnn_aug_percent"])
        for (dy, dx), scores in zip(OFFSETS, predictions.T):
            writer.writerow([dy, dx, *[f"{score:.6f}" for score in scores]])


def choose_font(path):
    if path:
        font_manager.fontManager.addfont(str(path))
        return font_manager.FontProperties(fname=str(path)).get_name()
    windows_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "simhei.ttf"
    if windows_font.is_file():
        return choose_font(windows_font)
    for name in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "PingFang SC", "SimHei"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError("Install a CJK font or pass --font with a Chinese TrueType/OpenType font")


def save_figures(directory, summary, images, font):
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    mean, sd = np.array(summary["accuracy_mean"]), np.array(summary["accuracy_sd"])
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    fig.subplots_adjust(left=.10, right=.98, bottom=.19, top=.84)
    ax.axvspan(3, 6.17, color="#eaf1f3", zorder=0)
    ax.axvline(3, color="#acc2c6", linestyle=":", linewidth=1)
    ax.text(5.96, 90, "超出训练增强范围", color=MUTED, ha="right", va="bottom", fontsize=9)
    for index, (name, color) in enumerate(zip(NAMES, COLORS)):
        ax.errorbar(MAGNITUDES, mean[index], yerr=sd[index], label=name, color=color,
                    linewidth=1.8, elinewidth=1, capsize=2.5, markersize=4.5,
                    linestyle="-" if index % 2 else "--", marker="o" if index % 2 else "s")
    ax.set(xlim=(-.12, 6.17), ylim=(9, 98), xticks=MAGNITUDES, yticks=[10, 30, 50, 70, 90],
           xlabel="平移幅度（像素）", ylabel="测试准确率（%）")
    ax.grid(axis="y", color="#d2dcdf", linewidth=.7)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.04), ncol=4, frameon=False,
              columnspacing=1.2, handlelength=1.85)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c5d1d6")
    ax.tick_params(axis="both", length=0, pad=5)
    fig.savefig(directory / "accuracy.png", dpi=220, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    fig.subplots_adjust(left=.115, right=.98, bottom=.18, top=.86)
    recall = np.array(summary["recall_at_4"])
    order = np.argsort(recall[3], kind="stable")
    y = np.arange(len(CLASSES))
    ax.hlines(y, recall[2, order], recall[3, order], color="#bacbcc", linewidth=1.4)
    ax.scatter(recall[2, order], y, color=COLORS[2], marker="s", s=28, label="CNN", zorder=3)
    ax.scatter(recall[3, order], y, color=COLORS[3], s=35, label="CNN + 平移增强", zorder=3)
    ax.set(xlim=(0, 102), yticks=y, yticklabels=[CLASSES[i] for i in order],
           xticks=np.arange(0, 101, 20), xlabel="类别召回率（%）")
    ax.grid(axis="x", color="#d2dcdf", linewidth=.7)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=4)
    fig.savefig(directory / "recall.png", dpi=220, facecolor="white")
    plt.close(fig)

    for case in summary["cases"]:
        source = images[case["image_id"]:case["image_id"] + 1]
        shifted = translate(source, *case["offset"])
        for key, image in (("original", source), ("shifted", shifted)):
            pixels = image.squeeze().numpy()
            plt.imsave(directory / f"{case['case']}_{key}.png", np.repeat(np.repeat(pixels, 5, 0), 5, 1),
                       cmap="gray", vmin=0, vmax=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    metadata, predictions, labels, energy, groups = read_results(args.results_dir)
    summary = summarize(predictions, labels, energy, groups)
    save_csv(args.results_dir, summary, metadata["seeds"])
    (args.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.figure_dir:
        download_data(args.data_dir)
        images, _ = read_split(args.data_dir, "t10k", 10000)
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        save_figures(args.figure_dir, summary, images, choose_font(args.font))


if __name__ == "__main__":
    main()
