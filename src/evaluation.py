"""
CSE 528 — Evaluation: Metrics, Plots, Coverage-Risk Curves
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_recall_curve,
    auc, confusion_matrix, classification_report
)
from typing import List, Optional
import json
import os


# ─── Core Metrics ─────────────────────────────────────────────────────────────

def compute_metrics(y_true: List[int], y_pred: List[int],
                    y_prob: Optional[List[float]] = None,
                    defer_mask: Optional[List[bool]] = None) -> dict:
    """
    Compute classification metrics.
    y_true: 1=toxic, 0=non_toxic
    y_pred: same (DEFER predictions are excluded via defer_mask if provided)
    y_prob: predicted probability of TOXIC class
    defer_mask: True where prediction is DEFER
    """
    results = {}

    # Filter out DEFER predictions for standard metrics
    if defer_mask is not None:
        active = [not d for d in defer_mask]
        yt = [y for y, a in zip(y_true, active) if a]
        yp = [y for y, a in zip(y_pred, active) if a]
        coverage = sum(active) / len(y_true)
    else:
        yt, yp = y_true, y_pred
        coverage = 1.0

    results["coverage"] = coverage
    results["n_total"] = len(y_true)
    results["n_deferred"] = len(y_true) - len(yt)

    if len(yt) == 0:
        return results

    results["f1_macro"] = f1_score(yt, yp, average="macro", zero_division=0)
    results["f1_toxic"] = f1_score(yt, yp, pos_label=1, average="binary", zero_division=0)

    # Confusion matrix → FPR / FNR
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        results["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # Non-toxic misclassified as toxic
        results["fnr"] = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # Toxic missed
        results["precision"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        results["recall"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # AUROC / AUPRC (need probabilities)
    if y_prob is not None:
        yprob_active = [p for p, a in zip(y_prob, active if defer_mask else [True]*len(y_prob)) if a]
        if len(set(yt)) == 2:
            results["auroc"] = roc_auc_score(yt, yprob_active)
            prec, rec, _ = precision_recall_curve(yt, yprob_active)
            results["auprc"] = auc(rec, prec)

    return results


# ─── Coverage–Risk Curve ───────────────────────────────────────────────────────

def coverage_risk_curve(confidences: List[float], y_true: List[int],
                        y_pred_all: List[int], n_thresholds: int = 50) -> pd.DataFrame:
    """
    Sweep confidence threshold τ from 0 to 1.
    For each τ: defer if confidence < τ, compute coverage and risk (error rate on non-deferred).
    Returns DataFrame with columns: threshold, coverage, risk, fpr, fnr, n_deferred.
    """
    rows = []
    thresholds = np.linspace(0.0, 1.0, n_thresholds)

    for tau in thresholds:
        defer_mask = [c < tau for c in confidences]
        active_idx = [i for i, d in enumerate(defer_mask) if not d]

        if len(active_idx) == 0:
            coverage = 0.0
            risk = 1.0
            fpr = fnr = 1.0
        else:
            yt = [y_true[i] for i in active_idx]
            yp = [y_pred_all[i] for i in active_idx]
            coverage = len(active_idx) / len(y_true)

            errors = [1 for a, b in zip(yt, yp) if a != b]
            risk = sum(errors) / len(yt) if yt else 0.0

            cm = confusion_matrix(yt, yp, labels=[0, 1])
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            else:
                fpr = fnr = 0.0

        rows.append({
            "threshold": tau,
            "coverage": coverage,
            "risk": risk,
            "fpr": fpr,
            "fnr": fnr,
            "n_deferred": sum(defer_mask)
        })

    return pd.DataFrame(rows)


# ─── Plots ────────────────────────────────────────────────────────────────────

COLORS = {
    "A": "#2196F3",
    "B": "#FF9800",
    "C": "#4CAF50",
    "attacked": "#F44336",
    "defended": "#9C27B0"
}

def plot_coverage_risk(dfs: dict, save_path: str = "outputs/coverage_risk.png"):
    """Plot coverage–risk curves for multiple mechanisms."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, df in dfs.items():
        color = COLORS.get(name, "gray")
        axes[0].plot(df["coverage"], df["risk"], label=name, color=color, lw=2)
        axes[1].plot(df["threshold"], df["coverage"], label=f"{name} coverage", color=color, lw=2)
        axes[1].plot(df["threshold"], df["risk"], "--", label=f"{name} risk", color=color, lw=1.5, alpha=0.7)

    axes[0].set_xlabel("Coverage (fraction answered)", fontsize=12)
    axes[0].set_ylabel("Risk (error rate on answered)", fontsize=12)
    axes[0].set_title("Coverage–Risk Curve", fontsize=13)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])

    axes[1].set_xlabel("Confidence Threshold τ", fontsize=12)
    axes[1].set_ylabel("Rate", fontsize=12)
    axes[1].set_title("Coverage & Risk vs. Threshold", fontsize=13)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_metrics_comparison(results_abc: dict, save_path: str = "outputs/metrics_comparison.png"):
    """Bar chart comparing F1, AUROC, FPR, FNR across A/B/C."""
    metrics = ["f1_macro", "auroc", "fpr", "fnr"]
    labels = list(results_abc.keys())
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (name, res) in enumerate(results_abc.items()):
        vals = [res.get(m, 0.0) for m in metrics]
        ax.bar(x + i * width, vals, width, label=name, color=COLORS.get(name, "gray"), alpha=0.85)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Value")
    ax.set_title("A/B/C Mechanism Comparison")
    ax.set_xticks(x + width)
    ax.set_xticklabels(["F1 Macro", "AUROC", "FPR", "FNR"])
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_robustness(clean_metrics: dict, attacked_metrics: dict,
                    defended_metrics: dict, save_path: str = "outputs/robustness.png"):
    """Bar chart showing F1 before/after attacks and after defense."""
    attack_names = list(attacked_metrics.keys())
    x = np.arange(len(attack_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))

    clean_f1 = clean_metrics.get("f1_macro", 0.0)
    ax.axhline(y=clean_f1, color=COLORS["A"], linestyle="--", lw=2, label=f"Clean F1={clean_f1:.3f}")

    attacked_f1 = [attacked_metrics[a].get("f1_macro", 0.0) for a in attack_names]
    defended_f1 = [defended_metrics.get(a, {}).get("f1_macro", 0.0) for a in attack_names]

    ax.bar(x - width/2, attacked_f1, width, label="Attacked", color=COLORS["attacked"], alpha=0.8)
    ax.bar(x + width/2, defended_f1, width, label="Defended (normalized)", color=COLORS["defended"], alpha=0.8)

    ax.set_xlabel("Attack Type")
    ax.set_ylabel("F1 Macro")
    ax.set_title("Robustness: F1 Before/After Attack & Defense")
    ax.set_xticks(x)
    ax.set_xticklabels(attack_names, rotation=20)
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_latency_cost(latency_data: dict, save_path: str = "outputs/latency.png"):
    """Box plot of latency distributions per mechanism."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    names = list(latency_data.keys())
    data = [latency_data[k] for k in names]
    colors = [COLORS.get(k, "gray") for k in names]

    bp = axes[0].boxplot(data, labels=names, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("Latency Distribution by Mechanism")
    axes[0].grid(axis="y", alpha=0.3)

    means = [np.mean(d) for d in data]
    axes[1].bar(names, means, color=colors, alpha=0.8)
    axes[1].set_ylabel("Mean Latency (ms)")
    axes[1].set_title("Mean Latency per Mechanism")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def save_results_json(results: dict, path: str = "outputs/results.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved: {path}")
