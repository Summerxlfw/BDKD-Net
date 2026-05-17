#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated_figures"
MASTER = ROOT / "tables/paper10_writing_master_results.csv"
KD_LOSS = ROOT / "tables/kd_loss_breakdown.csv"
ABLATION = ROOT / "tables/paper10_kd_ablation_8row.csv"
FIG4_MANIFEST = ROOT / "manifests/Fig4_selected_cases_manifest.csv"
PROBS = ROOT / "prediction_maps/bdkd_net"
ASSETS = ROOT / "qualitative_assets/fig4"
S2_MANIFEST = ROOT / "manifests/FigS2_selected_cases_manifest.csv"
S2_ASSETS = ROOT / "qualitative_assets/figS2"
S4_ASSETS = ROOT / "qualitative_assets/figS4_lraspp"
S4_SERVER_MANIFEST = ROOT / "manifests/FigS4_external_baseline_qualitative_manifest.csv"

DISPLAY_NAME = {
    "BDKD-Net (+A+B+C)": "BDKD-Net",
    "MobileNetV3-Large-UNet": "MV3L-UNet",
    "LRASPP-MV3-L": "LRASPP-MV3L",
    "DeepLabV3-MV3-L pretrained": "DeepLabV3-MV3L",
}

GROUP_BY_NAME = {
    "BDKD-Net (+A+B+C)": "main",
    "MobileNetV2-UNet": "compact",
    "LRASPP-MV3-L": "compact",
    "MobileNetV3-Large-UNet": "compact",
    "DeepLabV3-MV3-L pretrained": "mid",
    "PraNet": "full",
    "SANet": "full",
    "Polyp-PVT": "full",
    "CFANet": "full",
    "M2SNet": "full",
    "SSFormer-L": "full",
}

GROUP_STYLE = {
    "main": {"color": "#E63946", "marker": "*", "s": 300, "zorder": 10, "edgecolors": "black", "linewidths": 1.5},
    "compact": {"color": "#457B9D", "marker": "o", "s": 100, "zorder": 5, "edgecolors": "white", "linewidths": 0.8},
    "mid": {"color": "#F4A261", "marker": "D", "s": 120, "zorder": 5, "edgecolors": "white", "linewidths": 0.8},
    "full": {"color": "#A8DADC", "marker": "s", "s": 80, "zorder": 3, "edgecolors": "#6C757D", "linewidths": 0.5},
}


def ensure_dirs() -> None:
    for name in ["main_figures", "supplement_figures", "manifests"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def binary_edge(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    dil = ndi.binary_dilation(mask, iterations=iterations)
    ero = ndi.binary_erosion(mask, iterations=iterations)
    return np.logical_xor(dil, ero)


def overlay_edges(
    image: np.ndarray,
    gt: np.ndarray | None = None,
    coarse: np.ndarray | None = None,
    bdkd: np.ndarray | None = None,
) -> np.ndarray:
    out = image.astype(np.float32).copy()
    if gt is not None:
        out[binary_edge(gt > 0.5, 2)] = [255, 255, 255]
    if coarse is not None:
        out[binary_edge(coarse > 0.5, 2)] = [190, 190, 190]
    if bdkd is not None:
        out[binary_edge(bdkd > 0.5, 2)] = [0, 140, 128]
    return np.clip(out, 0, 255).astype(np.uint8)


def boundary_panel(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    panel = np.zeros((*mask.shape, 3), dtype=np.uint8)
    panel[binary_edge(mask > 0.5, 2)] = color
    return panel


def mask_panel(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    panel = np.zeros((*mask.shape, 3), dtype=np.uint8)
    panel[mask > 0.5] = color
    return panel


def lesion_crop_box(masks: list[np.ndarray], image_shape: tuple[int, int, int]) -> tuple[slice, slice]:
    h, w = image_shape[:2]
    union = np.zeros((h, w), dtype=bool)
    for m in masks:
        union |= m.astype(bool)
    if not union.any():
        return slice(0, h), slice(0, w)
    ys, xs = np.where(union)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    lesion_h, lesion_w = y1 - y0, x1 - x0
    pad = max(28, int(0.45 * max(lesion_h, lesion_w)))
    y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
    x0, x1 = max(0, x0 - pad), min(w, x1 + pad)

    min_side = min(min(h, w), 180)
    crop_h, crop_w = y1 - y0, x1 - x0
    if crop_h < min_side:
        extra = min_side - crop_h
        y0 = max(0, y0 - extra // 2)
        y1 = min(h, y1 + extra - extra // 2)
    if crop_w < min_side:
        extra = min_side - crop_w
        x0 = max(0, x0 - extra // 2)
        x1 = min(w, x1 + extra - extra // 2)
    return slice(y0, y1), slice(x0, x1)


def crop_case(
    image: np.ndarray,
    gt: np.ndarray,
    coarse: np.ndarray,
    bdkd: np.ndarray,
    teacher: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sy, sx = lesion_crop_box([gt > 0.5, coarse > 0.5, bdkd > 0.5], image.shape)
    return image[sy, sx], gt[sy, sx], coarse[sy, sx], bdkd[sy, sx], teacher[sy, sx]


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0
    return arr


def read_binary_mask(path: Path, threshold: float) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L")).astype(np.float32)
    return (arr > float(threshold)).astype(np.float32)


def build_fig2_tradeoff_clean() -> None:
    df = pd.read_csv(MASTER)
    rows = []
    for _, row in df.iterrows():
        source_name = row["method"]
        if source_name not in GROUP_BY_NAME:
            continue
        if row["placement"] not in {"MAIN_TABLE", "SUPPLEMENTARY"}:
            continue
        if pd.isna(row["gflops"]) or pd.isna(row["external_avg_dice"]):
            continue
        rows.append(
            {
                "name": DISPLAY_NAME.get(source_name, source_name),
                "source_name": source_name,
                "params": float(row["params_m"]) if not pd.isna(row["params_m"]) else 1.0,
                "gflops": float(row["gflops"]),
                "external_avg": float(row["external_avg_dice"]),
                "group": GROUP_BY_NAME[source_name],
            }
        )

    fig, ax = plt.subplots(1, 1, figsize=(7, 5), dpi=300)
    for item in rows:
        name = item["name"]
        group = item["group"]
        style = GROUP_STYLE[group]
        ax.scatter(
            item["gflops"],
            item["external_avg"],
            s=style["s"] if group != "main" else style["s"] * (item["params"] / 3.0),
            c=style["color"],
            marker=style["marker"],
            edgecolors=style["edgecolors"],
            linewidths=style["linewidths"],
            zorder=style["zorder"],
        )
        if name == "BDKD-Net":
            ax.annotate(
                name,
                (item["gflops"], item["external_avg"]),
                textcoords="offset points",
                xytext=(10, 10),
                fontsize=10,
                fontweight="bold",
                color="#E63946",
            )
        elif name == "CFANet":
            ax.annotate(name, (item["gflops"], item["external_avg"]), textcoords="offset points", xytext=(-40, -14), fontsize=7, color="#6C757D")
        elif name in {"Polyp-PVT", "SANet", "MV3L-UNet", "LRASPP-MV3L", "PraNet"}:
            yoff = -12 if name in {"Polyp-PVT", "MV3L-UNet", "PraNet"} else 6
            color = "#457B9D" if name in {"MV3L-UNet", "LRASPP-MV3L"} else "#6C757D"
            ax.annotate(name, (item["gflops"], item["external_avg"]), textcoords="offset points", xytext=(8, yoff), fontsize=8, color=color)
        else:
            ax.annotate(name, (item["gflops"], item["external_avg"]), textcoords="offset points", xytext=(6, 6), fontsize=7, color="#6C757D")

    ax.set_xlabel("GFLOPs", fontsize=12)
    ax.set_ylabel("External Avg Dice", fontsize=12)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 100)
    ax.set_ylim(0.70, 0.84)
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#E63946", markersize=14, markeredgecolor="black", label="BDKD-Net (ours)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#457B9D", markersize=9, markeredgecolor="white", label="Compact baselines"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#A8DADC", markersize=8, markeredgecolor="#6C757D", label="Full-size baselines"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"main_figures/Fig2_tradeoff_scatter.{ext}", bbox_inches="tight")
    plt.close(fig)


def build_fig4() -> None:
    df = pd.read_csv(FIG4_MANIFEST)
    rows = []
    for _, r in df.iterrows():
        idx = f"{int(r.rank_index):04d}"
        image_path = next((ASSETS / "images").glob(f"{idx}.*"))
        mask_path = next((ASSETS / "masks").glob(f"{idx}.*"))
        image = read_rgb(image_path)
        gt = read_binary_mask(mask_path, r.threshold)
        coarse = np.load(PROBS / f"{idx}_coarse.npy")
        bdkd = np.load(PROBS / f"{idx}_bdkd.npy")
        teacher = np.load(PROBS / f"{idx}_teacher.npy")
        image, gt, coarse, bdkd, teacher = crop_case(image, gt, coarse, bdkd, teacher)
        rows.append(
            {
                "idx": idx,
                "dataset": r.dataset,
                "sample_id": str(r.sample_id),
                "image": image,
                "gt_boundary": boundary_panel(gt, (255, 255, 255)),
                "coarse_boundary": boundary_panel(coarse, (190, 190, 190)),
                "bdkd_boundary": boundary_panel(bdkd, (0, 180, 170)),
                "overlay": overlay_edges(image, gt=gt, bdkd=bdkd),
            }
        )

    headers = ["Image", "GT boundary", "No-detail-adapter\nboundary", "BDKD-Net\nboundary", "GT vs BDKD\noverlay"]
    fig, axes = plt.subplots(len(rows), len(headers), figsize=(8.6, 10.4), dpi=300)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.955, bottom=0.015, wspace=0.025, hspace=0.08)
    for j, h in enumerate(headers):
        axes[0, j].set_title(h, fontsize=9.2, fontweight="bold", pad=5)
    for i, row in enumerate(rows):
        panels = [row["image"], row["gt_boundary"], row["coarse_boundary"], row["bdkd_boundary"], row["overlay"]]
        for j, panel in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"main_figures/Fig4_qualitative_boundary_grid.{ext}", bbox_inches="tight")
    plt.close(fig)

    provenance = {
        "figure": "Fig4_qualitative_boundary_grid",
        "generated_from": {
            "case_manifest": str(FIG4_MANIFEST),
            "raw_images_and_masks": str(ASSETS),
            "probability_maps": str(PROBS),
        },
        "model_provenance": {
            "coarse_comparison": "bdkd_no_detail_adapter student from the 2026-05-11 Paper10 partialconv3 ablation scan; also recorded per case in Fig4_selected_cases_manifest.csv coarse_source",
            "bdkd_net": "full_bdkd_partialconv3 prediction maps from 2026-05-11 partialconv3 ablation scan",
            "teacher_boundary": "frozen teacher probability maps are part of the source packet for Fig.1 method cues but are not shown as competing prediction columns in Fig.4",
        },
        "claim_boundary": "Qualitative evidence for boundary-aware distillation and contour alignment. Does not include LRASPP/MV3L prediction columns because those maps were not part of this locked Fig.1/Fig.4 asset scan.",
        "display_processing": "Panels are cropped around the union of GT, no-detail-adapter student, and BDKD foreground for readability. Boundary-only panels show contour evidence rather than filled mask area; the final overlay contains GT and BDKD-Net boundaries only.",
        "mask_thresholding": "GT masks are binarized with the per-case threshold recorded in Fig4_selected_cases_manifest.csv; BKAI uses threshold 0, other selected datasets use threshold 127.",
    }
    (OUT / "manifests/Fig4_generation_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def build_s2() -> None:
    df = pd.read_csv(S2_MANIFEST)
    rows = []
    for _, r in df.iterrows():
        idx = f"{int(r.rank_index):04d}"
        image_path = next((S2_ASSETS / "images").glob(f"{idx}.*"))
        mask_path = next((S2_ASSETS / "masks").glob(f"{idx}.*"))
        image = read_rgb(image_path)
        gt = read_binary_mask(mask_path, r.threshold)
        coarse = np.load(PROBS / f"{idx}_coarse.npy")
        bdkd = np.load(PROBS / f"{idx}_bdkd.npy")
        teacher = np.load(PROBS / f"{idx}_teacher.npy")
        image, gt, coarse, bdkd, teacher = crop_case(image, gt, coarse, bdkd, teacher)
        rows.append(
            {
                "idx": idx,
                "dataset": r.dataset,
                "image": image,
                "gt_boundary": boundary_panel(gt, (255, 255, 255)),
                "coarse_boundary": boundary_panel(coarse, (190, 190, 190)),
                "bdkd_boundary": boundary_panel(bdkd, (0, 180, 170)),
                "overlay": overlay_edges(image, gt=gt, bdkd=bdkd),
            }
        )

    headers = ["Image", "GT boundary", "No-detail-adapter\nboundary", "BDKD-Net\nboundary", "GT vs BDKD\noverlay"]
    fig, axes = plt.subplots(len(rows), len(headers), figsize=(8.6, 12.8), dpi=300)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.962, bottom=0.015, wspace=0.025, hspace=0.07)
    for j, h in enumerate(headers):
        axes[0, j].set_title(h, fontsize=9.0, fontweight="bold", pad=5)
    for i, row in enumerate(rows):
        panels = [row["image"], row["gt_boundary"], row["coarse_boundary"], row["bdkd_boundary"], row["overlay"]]
        for j, panel in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"supplement_figures/FigS2_more_boundary_examples.{ext}", bbox_inches="tight")
    plt.close(fig)

    provenance = {
        "figure": "FigS2_more_boundary_examples",
        "generated_from": {
            "case_manifest": str(S2_MANIFEST),
            "raw_images_and_masks": str(S2_ASSETS),
            "probability_maps": str(PROBS),
        },
        "model_provenance": {
            "coarse_comparison": "bdkd_no_detail_adapter student from the 2026-05-11 Paper10 partialconv3 ablation scan; also recorded per case in FigS2_selected_cases_manifest.csv coarse_source",
            "bdkd_net": "full_bdkd_partialconv3 maps from the same locked scan",
        },
        "claim_boundary": "Supplementary contour-alignment examples only; not a quantitative replacement for table metrics.",
        "display_processing": "Panels are cropped around the union of GT, no-detail-adapter student, and BDKD foreground for readability. Boundary-only panels show contour evidence rather than filled mask area; the final overlay contains GT and BDKD-Net boundaries only.",
        "mask_thresholding": "GT masks are binarized with the per-case threshold recorded in FigS2_selected_cases_manifest.csv; BKAI uses threshold 0, other selected datasets use threshold 127.",
    }
    (OUT / "manifests/FigS2_generation_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def build_s4_external_baseline() -> None:
    df = pd.read_csv(S4_SERVER_MANIFEST)
    rows = []
    local_manifest_rows = []
    for _, r in df.iterrows():
        idx = f"{int(r.rank_index):04d}"
        image_path = next((ASSETS / "images").glob(f"{idx}.*"))
        mask_path = next((ASSETS / "masks").glob(f"{idx}.*"))
        baseline_prob_path = S4_ASSETS / "baseline_probs" / f"{idx}_lraspp_mv3l_s42.npy"
        baseline_mask_path = S4_ASSETS / "baseline_masks" / f"{idx}_lraspp_mv3l_s42_mask.png"
        bdkd_prob_path = PROBS / f"{idx}_bdkd.npy"

        image = read_rgb(image_path)
        gt = read_binary_mask(mask_path, r.threshold)
        baseline = np.load(baseline_prob_path)
        bdkd = np.load(bdkd_prob_path)
        sy, sx = lesion_crop_box([gt > 0.5, baseline > 0.5, bdkd > 0.5], image.shape)
        image_c = image[sy, sx]
        gt_c = gt[sy, sx]
        baseline_c = baseline[sy, sx]
        bdkd_c = bdkd[sy, sx]

        rows.append(
            {
                "idx": idx,
                "dataset": r.dataset,
                "sample_id": str(r.sample_id),
                "image": image_c,
                "gt_boundary": boundary_panel(gt_c, (255, 255, 255)),
                "baseline_boundary": boundary_panel(baseline_c, (190, 190, 190)),
                "bdkd_boundary": boundary_panel(bdkd_c, (0, 180, 170)),
                "overlay": overlay_edges(image_c, gt=gt_c, coarse=baseline_c, bdkd=bdkd_c),
            }
        )
        local_manifest_rows.append(
            {
                "rank_index": int(r.rank_index),
                "dataset": r.dataset,
                "sample_id": str(r.sample_id),
                "threshold": int(r.threshold),
                "image_path": str(image_path.resolve()),
                "gt_path": str(mask_path.resolve()),
                "baseline_name": "LRASPP-MV3L",
                "baseline_probability_path": str(baseline_prob_path.resolve()),
                "baseline_mask_path": str(baseline_mask_path.resolve()),
                "bdkd_name": "BDKD-Net",
                "bdkd_probability_path": str(bdkd_prob_path.resolve()),
                "baseline_source_checkpoint": str(r.baseline_checkpoint),
                "baseline_source_run": "runs/paper10_prewriting_hardening_2026-05-09/lraspp",
                "baseline_seed": int(r.baseline_seed),
                "bdkd_source": "full_bdkd_partialconv3 maps from 2026-05-11 Paper10 partialconv3 ablation asset packet",
                "source_case_manifest": "Fig4_selected_cases_manifest.csv",
            }
        )

    headers = ["Image", "GT boundary", "LRASPP-MV3L\nboundary", "BDKD-Net\nboundary", "GT vs methods\noverlay"]
    fig, axes = plt.subplots(len(rows), len(headers), figsize=(8.6, 7.2), dpi=300)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.015, wspace=0.025, hspace=0.08)
    for j, h in enumerate(headers):
        axes[0, j].set_title(h, fontsize=9.0, fontweight="bold", pad=5)
    for i, row in enumerate(rows):
        panels = [row["image"], row["gt_boundary"], row["baseline_boundary"], row["bdkd_boundary"], row["overlay"]]
        for j, panel in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"supplement_figures/FigS4_external_baseline_qualitative_boundary.{ext}", bbox_inches="tight")
    plt.close(fig)

    manifest_path = OUT / "manifests/FigS4_external_baseline_qualitative_manifest.csv"
    pd.DataFrame(local_manifest_rows).to_csv(manifest_path, index=False)
    provenance = {
        "figure": "FigS4_external_baseline_qualitative_boundary",
        "generated_from": {
            "server_export_manifest": str(S4_SERVER_MANIFEST),
            "local_case_images_and_masks": str(ASSETS),
            "baseline_probability_maps": str(S4_ASSETS / "baseline_probs"),
            "bdkd_probability_maps": str(PROBS),
            "local_manifest": str(manifest_path),
        },
        "model_provenance": {
            "external_baseline": "LRASPP-MV3L, seed 42, checkpoint recorded per row in FigS4_external_baseline_qualitative_manifest.csv",
            "bdkd_net": "full_bdkd_partialconv3 maps from the locked 2026-05-11 Paper10 partialconv3 ablation asset packet",
        },
        "claim_boundary": "Supplementary optional qualitative external-baseline comparison. This figure is not the main mechanism figure and should not be used as population-level SOTA proof.",
        "display_processing": "Boundary-only panels. The final overlay contains at most GT, LRASPP-MV3L, and BDKD-Net boundaries.",
        "mask_thresholding": "GT masks are binarized with the per-case threshold recorded in FigS4_external_baseline_qualitative_manifest.csv; selected cases all use threshold 127.",
    }
    (OUT / "manifests/FigS4_generation_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def build_fig3_polished() -> None:
    df = pd.read_csv(ABLATION)
    variants = [
        "Scratch", "+A", "+B", "+C", "+A+B", "+A+C", "+B+C", "+A+B+C\n(full)"
    ]
    components = [
        "None",
        "Response",
        "Boundary",
        "Detail",
        "Response +\nBoundary",
        "Response +\nDetail",
        "Boundary +\nDetail",
        "Response +\nBoundary + Detail",
    ]
    columns = ["Variant", "KD components", "Dev Dice", "Dev BF1@t3"]
    metric_cols = ["dev_dice_mean", "dev_bf1_t3_mean"]
    cell_text = []
    for i, (_, row) in enumerate(df.iterrows()):
        cell_text.append(
            [
                variants[i],
                components[i],
                f"{row['dev_dice_mean']:.4f}",
                f"{row['dev_bf1_t3_mean']:.4f}",
            ]
        )

    best_rows = {
        "dev_dice_mean": int(df["dev_dice_mean"].astype(float).idxmax()),
        "dev_bf1_t3_mean": int(df["dev_bf1_t3_mean"].astype(float).idxmax()),
    }

    fig, ax = plt.subplots(figsize=(8.8, 3.9), dpi=300)
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.16, 0.38, 0.22, 0.24],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1.0, 1.55)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor("#0B5F68")
            cell.set_text_props(color="white", fontweight="bold")
            cell.set_linewidth(0.9)
        else:
            cell.set_facecolor("#F8FAFB" if row % 2 == 0 else "white")
            if col in [0, 1]:
                cell.set_text_props(ha="left")

    metric_to_table_col = {"dev_dice_mean": 2, "dev_bf1_t3_mean": 3}
    for metric in metric_cols:
        table_row = best_rows[metric] + 1
        table_col = metric_to_table_col[metric]
        cell = table[(table_row, table_col)]
        cell.set_facecolor("#FFF3BF")
        cell.set_text_props(fontweight="bold", color="#111111")

    fig.tight_layout(pad=0.25)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"main_figures/Fig3_kd_ablation_8row.{ext}", bbox_inches="tight")
    plt.close(fig)


def build_s1() -> None:
    df = pd.read_csv(MASTER)
    methods = [
        "BDKD-Net (+A+B+C)",
        "Student scratch",
        "MobileNetV2-UNet",
        "LRASPP-MV3-L",
        "MobileNetV3-Large-UNet",
        "PraNet",
        "SANet",
        "Polyp-PVT",
        "CFANet",
        "M2SNet",
    ]
    datasets = ["ext_ColonDB", "ext_CVC300", "ext_ETIS", "ext_BKAI"]
    plot = df[df["method"].isin(methods)].set_index("method").loc[methods, datasets]
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=300)
    data = plot.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#E6E6E6")
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(["ColonDB", "CVC-300", "ETIS", "BKAI"], fontsize=8)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=7, color="#555555", fontstyle="italic")
            else:
                color = "white" if val < 0.35 or val > 0.75 else "#1b1b1b"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7, color=color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Dice", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"supplement_figures/FigS1_per_dataset_external_breakdown.{ext}", bbox_inches="tight")
    plt.close(fig)
    plot.to_csv(OUT / "manifests/FigS1_source_values.csv")


def build_s3() -> None:
    df = pd.read_csv(KD_LOSS)
    df = df[df["variant"] == "Student_BDKD_full"].copy()
    grouped = df.groupby("epoch", as_index=False)[
        ["response_kd_loss", "boundary_kd_loss", "feature_kd_loss", "gate_mean"]
    ].mean()
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    colors = {
        "response_kd_loss": "#4c78a8",
        "boundary_kd_loss": "#00a6a6",
        "feature_kd_loss": "#7b4ab2",
    }
    labels = {
        "response_kd_loss": "Response KD",
        "boundary_kd_loss": "Boundary KD",
        "feature_kd_loss": "Detail feature KD",
    }
    for col in ["response_kd_loss", "boundary_kd_loss", "feature_kd_loss"]:
        ax1.plot(grouped["epoch"], grouped[col], label=labels[col], color=colors[col], linewidth=2.0)
    ax1.set_xlabel("Epoch", fontsize=9)
    ax1.set_ylabel("Mean KD loss", fontsize=9)
    ax1.tick_params(labelsize=8)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.55)
    ax2 = ax1.twinx()
    ax2.plot(grouped["epoch"], grouped["gate_mean"], color="#333333", linestyle="--", linewidth=1.6, label="Detail gate mean")
    ax2.set_ylabel("Gate mean", fontsize=9)
    ax2.tick_params(labelsize=8)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"supplement_figures/FigS3_kd_loss_dynamics.{ext}", bbox_inches="tight")
    plt.close(fig)
    grouped.to_csv(OUT / "manifests/FigS3_source_values_full_bdkd.csv", index=False)


def main() -> None:
    ensure_dirs()
    build_fig2_tradeoff_clean()
    build_fig3_polished()
    build_fig4()
    build_s2()
    build_s4_external_baseline()
    build_s1()
    build_s3()


if __name__ == "__main__":
    main()
