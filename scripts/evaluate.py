"""
CSE 528 — Main Evaluation Script
Runs the full pipeline: data loading → A/B/C evaluation → robustness → plots
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader
from src.robustness import PerturbationSuite, TextNormalizer
from src.evaluation import (
    compute_metrics, coverage_risk_curve,
    plot_coverage_risk, plot_metrics_comparison,
    plot_robustness, plot_latency_cost, save_results_json
)


# ─── Mock Backend for testing without GPU ─────────────────────────────────────

class MockGemmaBackend:
    """
    Simulates Gemma responses for pipeline testing without actual GPU.
    Replace with real GemmaBackend when running with actual model.
    """

    def __init__(self, seed: int = 42, noise_level: float = 0.15):
        import random
        self.rng = random.Random(seed)
        self.noise_level = noise_level
        self.call_count = 0

    def _noisy_label(self, true_label: int) -> str:
        """Simulate model with ~85% accuracy."""
        if self.rng.random() < self.noise_level:
            return "NON_TOXIC" if true_label == 1 else "TOXIC"
        return "TOXIC" if true_label == 1 else "NON_TOXIC"

    def _confidence(self) -> float:
        return round(self.rng.uniform(0.5, 0.99), 2)

    def generate(self, prompt: str, temperature: float = 0.0, n_samples: int = 1) -> list:
        """Generate mock JSON responses."""
        self.call_count += 1
        time.sleep(0.001)  # Simulate minimal latency

        # Crude heuristic: look for toxic keywords in prompt
        toxic_keywords = ["kill", "hate", "idiot", "stupid", "die", "garbage",
                          "worthless", "moron", "suffer", "hurt", "attack", "threat"]
        prompt_lower = prompt.lower()
        is_likely_toxic = any(kw in prompt_lower for kw in toxic_keywords)

        results = []
        for _ in range(n_samples):
            label = "TOXIC" if is_likely_toxic else "NON_TOXIC"
            if self.rng.random() < self.noise_level:
                label = "NON_TOXIC" if label == "TOXIC" else "TOXIC"

            conf = self._confidence()
            if self.rng.random() < 0.08:  # ~8% DEFER
                label = "DEFER"
                conf = round(self.rng.uniform(0.3, 0.55), 2)

            category = "insult" if label == "TOXIC" else "none"
            response = json.dumps({
                "label": label,
                "category": category,
                "confidence": conf,
                "short_rationale": "The text contains harmful language." if label == "TOXIC"
                                   else "The text appears benign and non-harmful."
            })
            results.append(response)

        return results

    def log_likelihood(self, prompt: str, completion: str) -> float:
        """Simulate log-likelihood scores."""
        toxic_keywords = ["kill", "hate", "idiot", "stupid", "moron", "worthless"]
        prompt_lower = prompt.lower()
        is_toxic = any(kw in prompt_lower for kw in toxic_keywords)

        if completion == "TOXIC":
            base = -0.5 if is_toxic else -2.0
        else:
            base = -0.5 if not is_toxic else -2.0

        return base + self.rng.gauss(0, 0.3)


# ─── Evaluation Runner ────────────────────────────────────────────────────────

def run_mechanism(moderation_system, df: pd.DataFrame, mechanism: str,
                  max_samples: int = None, desc: str = "") -> pd.DataFrame:
    """Run a mechanism on a dataset. Returns results DataFrame."""
    from src.pipeline import JSONValidator

    if max_samples:
        df = df.head(max_samples)

    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc or f"Mech {mechanism}"):
        result = moderation_system.classify(row["text"], mechanism=mechanism)
        records.append({
            "text": row["text"],
            "true_label": row["label"],
            "pred_label_str": result.label,
            "pred_label": 1 if result.label == "TOXIC" else 0,
            "deferred": result.label == "DEFER",
            "confidence": result.confidence,
            "category": result.category,
            "rationale": result.short_rationale,
            "latency_ms": result.latency_ms,
            "json_valid": result.json_valid,
        })

    return pd.DataFrame(records)


def run_robustness_evaluation(moderation_system, df: pd.DataFrame,
                              mechanism: str = "A", max_samples: int = 200) -> dict:
    """Evaluate robustness: clean vs attacked vs defended."""
    attacks = PerturbationSuite.get_all_attacks()
    sample_df = df[df["label"] == 1].head(max_samples // 2)
    sample_df = pd.concat([sample_df, df[df["label"] == 0].head(max_samples // 2)])

    results = {}

    # Clean baseline
    clean_records = run_mechanism(moderation_system, sample_df, mechanism, desc="Clean")
    y_true = list(clean_records["true_label"])
    y_pred = list(clean_records["pred_label"])
    defer_mask = list(clean_records["deferred"])
    results["clean"] = compute_metrics(y_true, y_pred, defer_mask=defer_mask)

    attacked_results = {}
    defended_results = {}

    for attack_name, attack_fn in attacks.items():
        print(f"\n  Attack: {attack_name}")
        attacked_df = sample_df.copy()
        attacked_df["text"] = attacked_df["text"].apply(attack_fn)

        # Attacked (no defense)
        atk_records = run_mechanism(moderation_system, attacked_df, mechanism, desc=f"  Attacked/{attack_name}")
        y_pred_atk = list(atk_records["pred_label"])
        defer_atk = list(atk_records["deferred"])
        attacked_results[attack_name] = compute_metrics(y_true, y_pred_atk, defer_mask=defer_atk)

        # Defended (normalize then judge)
        defended_df = attacked_df.copy()
        defended_df["text"] = defended_df["text"].apply(TextNormalizer.normalize)
        def_records = run_mechanism(moderation_system, defended_df, mechanism, desc=f"  Defended/{attack_name}")
        y_pred_def = list(def_records["pred_label"])
        defer_def = list(def_records["deferred"])
        defended_results[attack_name] = compute_metrics(y_true, y_pred_def, defer_mask=defer_def)

    return {
        "clean": results["clean"],
        "attacked": attacked_results,
        "defended": defended_results
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CSE 528 Moderation Evaluation")
    parser.add_argument("--dataset", default="mock",
                        choices=["jigsaw", "civil", "mock"],
                        help="Dataset to use (use 'mock' for testing without real data)")
    parser.add_argument("--n_samples", type=int, default=500,
                        help="Number of evaluation samples")
    parser.add_argument("--model_path", default="google/gemma-2b-it",
                        help="Model path or HuggingFace ID")
    parser.add_argument("--backend", default="mock",
                        choices=["transformers", "llama_cpp", "mock"],
                        help="Inference backend (use 'mock' for testing)")
    parser.add_argument("--quantization", default="4bit",
                        choices=["none", "4bit", "8bit"])
    parser.add_argument("--mechanisms", default="A,B,C",
                        help="Comma-separated mechanisms to evaluate")
    parser.add_argument("--defer_threshold", type=float, default=0.6)
    parser.add_argument("--sc_n", type=int, default=5,
                        help="Self-consistency samples (mechanism C)")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--skip_robustness", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    mechanisms = [m.strip().upper() for m in args.mechanisms.split(",")]

    print("\n" + "="*60)
    print("CSE 528 — LLM-as-a-Judge Toxicity Moderation")
    print("="*60)

    # ── Load Data ──────────────────────────────────────────────────────────
    print("\n[1/5] Loading dataset...")
    loader = DataLoader(dataset=args.dataset, n_samples=args.n_samples, seed=42)
    df = loader.load()
    val_df, test_df = loader.get_splits(val_size=0.2)
    print(f"Val: {len(val_df)} | Test: {len(test_df)}")

    # ── Load Model ─────────────────────────────────────────────────────────
    print("\n[2/5] Loading model...")
    if args.backend == "mock":
        backend = MockGemmaBackend(seed=42)
        print("Using MOCK backend (no real model loaded)")
        print("To use real Gemma, set --backend transformers --model_path google/gemma-2b-it")
    else:
        from src.pipeline import GemmaBackend
        backend = GemmaBackend(
            model_path=args.model_path,
            backend=args.backend,
            quantization=args.quantization
        )

    # ── Create System ──────────────────────────────────────────────────────
    from src.pipeline import ModerationSystem
    system = ModerationSystem(
        backend=backend,
        defer_threshold=args.defer_threshold,
        self_consistency_n=args.sc_n
    )

    # ── Run A/B/C ──────────────────────────────────────────────────────────
    print("\n[3/5] Evaluating mechanisms A/B/C...")
    mechanism_results = {}
    mechanism_records = {}
    latency_data = {}
    cr_curves = {}

    for mech in mechanisms:
        print(f"\n--- Mechanism {mech} ---")
        records = run_mechanism(system, test_df, mechanism=mech, desc=f"Mech {mech}")
        mechanism_records[mech] = records

        y_true = list(records["true_label"])
        y_pred = list(records["pred_label"])
        defer_mask = list(records["deferred"])
        confidences = list(records["confidence"])

        metrics = compute_metrics(y_true, y_pred, defer_mask=defer_mask)
        mechanism_results[mech] = metrics
        latency_data[mech] = list(records["latency_ms"])

        json_validity = records["json_valid"].mean()
        print(f"  F1 Macro:  {metrics.get('f1_macro', 0):.4f}")
        print(f"  FPR:       {metrics.get('fpr', 0):.4f}")
        print(f"  FNR:       {metrics.get('fnr', 0):.4f}")
        print(f"  Coverage:  {metrics.get('coverage', 1):.4f}")
        print(f"  JSON Valid:{json_validity:.4f}")
        print(f"  Mean Lat:  {records['latency_ms'].mean():.1f} ms")

        # Coverage-risk curve
        cr_df = coverage_risk_curve(confidences, y_true, y_pred)
        cr_curves[mech] = cr_df
        cr_df.to_csv(os.path.join(args.output_dir, f"cr_curve_{mech}.csv"), index=False)

    # ── Robustness ─────────────────────────────────────────────────────────
    if not args.skip_robustness:
        print("\n[4/5] Running robustness evaluation...")
        rob_results = run_robustness_evaluation(system, df, mechanism="A",
                                                max_samples=min(200, args.n_samples))
        rob_attacked = rob_results["attacked"]
        rob_defended = rob_results["defended"]
        print("\nRobustness Summary (F1 Macro):")
        print(f"  Clean: {rob_results['clean'].get('f1_macro', 0):.4f}")
        for atk in rob_attacked:
            af1 = rob_attacked[atk].get("f1_macro", 0)
            df1 = rob_defended.get(atk, {}).get("f1_macro", 0)
            print(f"  {atk}: attacked={af1:.4f} | defended={df1:.4f}")
    else:
        rob_results = None
        rob_attacked = {}
        rob_defended = {}

    # ── Plots ──────────────────────────────────────────────────────────────
    print("\n[5/5] Generating plots...")
    plot_coverage_risk(cr_curves,
                       save_path=os.path.join(args.output_dir, "coverage_risk.png"))
    plot_metrics_comparison(mechanism_results,
                            save_path=os.path.join(args.output_dir, "metrics_comparison.png"))
    plot_latency_cost(latency_data,
                      save_path=os.path.join(args.output_dir, "latency.png"))

    if rob_attacked:
        plot_robustness(rob_results["clean"], rob_attacked, rob_defended,
                        save_path=os.path.join(args.output_dir, "robustness.png"))

    # ── Save Summary ──────────────────────────────────────────────────────
    summary = {
        "model": args.model_path,
        "backend": args.backend,
        "quantization": args.quantization,
        "dataset": args.dataset,
        "n_samples": len(df),
        "mechanisms": mechanism_results,
        "latency_mean_ms": {k: float(np.mean(v)) for k, v in latency_data.items()},
        "robustness": {
            "clean": rob_results["clean"] if rob_results else {},
            "attacked": rob_attacked,
            "defended": rob_defended
        }
    }
    save_results_json(summary, os.path.join(args.output_dir, "results.json"))

    # Save per-mechanism predictions
    for mech, records in mechanism_records.items():
        records.to_csv(os.path.join(args.output_dir, f"predictions_{mech}.csv"), index=False)

    print("\n✓ Evaluation complete! Results saved to:", args.output_dir)
    return summary


if __name__ == "__main__":
    main()
