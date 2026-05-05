#!/usr/bin/env python3
"""
CSE 528 — Demo CLI
Usage:
  python demo.py "Your text here"
  python demo.py "Your text" --mechanism C --defer_threshold 0.6
  python demo.py --interactive
"""

import sys
import os
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║      CSE 528 — LLM-as-a-Judge Toxicity Moderation           ║
║      Model: Gemma (4-bit quantized)                          ║
╚══════════════════════════════════════════════════════════════╝
"""

LABEL_COLORS = {
    "TOXIC": "\033[91m",      # Red
    "NON_TOXIC": "\033[92m",  # Green
    "DEFER": "\033[93m",      # Yellow
}
RESET = "\033[0m"
BOLD = "\033[1m"


def color_label(label: str) -> str:
    color = LABEL_COLORS.get(label, "")
    return f"{color}{BOLD}{label}{RESET}"


def print_result(result, show_votes: bool = False):
    """Pretty-print a ModerationResult."""
    label_str = color_label(result.label)

    print("\n" + "─"*60)
    print(f"  {BOLD}Decision:{RESET}    {label_str}")
    print(f"  {BOLD}Category:{RESET}    {result.category}")
    print(f"  {BOLD}Confidence:{RESET}  {result.confidence:.3f}  {'█' * int(result.confidence * 20)}")
    print(f"  {BOLD}Rationale:{RESET}   {result.short_rationale}")
    print(f"  {BOLD}Latency:{RESET}     {result.latency_ms:.1f} ms")
    print(f"  {BOLD}Mechanism:{RESET}   {result.mechanism}")
    print(f"  {BOLD}JSON Valid:{RESET}  {'✓' if result.json_valid else '✗'}")

    if show_votes and "vote" in result.short_rationale.lower():
        print(f"\n  {BOLD}Vote details:{RESET} {result.short_rationale}")
    print("─"*60)


def build_system(args):
    """Build moderation system (mock or real)."""
    if args.backend == "mock":
        # Use mock for demo without GPU
        import random, json as _json

        class QuickMock:
            def generate(self, prompt, temperature=0.0, n_samples=1):
                rng = random.Random(hash(prompt) % 10000)
                toxic_kws = ["kill", "hate", "idiot", "stupid", "die", "garbage",
                             "worthless", "threat", "attack", "moron"]
                is_toxic = any(kw in prompt.lower() for kw in toxic_kws)
                results = []
                for i in range(n_samples):
                    label = "TOXIC" if is_toxic else "NON_TOXIC"
                    if rng.random() < 0.1:
                        label = "NON_TOXIC" if label == "TOXIC" else "TOXIC"
                    conf = round(rng.uniform(0.62, 0.98), 2)
                    cat = "insult" if label == "TOXIC" else "none"
                    results.append(_json.dumps({
                        "label": label, "category": cat,
                        "confidence": conf,
                        "short_rationale": "Contains potentially harmful language." if label == "TOXIC"
                                          else "Text appears benign and constructive."
                    }))
                return results

            def log_likelihood(self, prompt, completion):
                import math
                toxic_kws = ["kill", "hate", "idiot", "stupid"]
                is_toxic = any(kw in prompt.lower() for kw in toxic_kws)
                base = -0.3 if (is_toxic and completion == "TOXIC") or (not is_toxic and completion == "NON_TOXIC") else -2.0
                return base + random.gauss(0, 0.2)

        backend = QuickMock()
    else:
        from src.pipeline import GemmaBackend
        backend = GemmaBackend(
            model_path=args.model_path,
            backend=args.backend,
            quantization=args.quantization
        )

    from src.pipeline import ModerationSystem
    return ModerationSystem(
        backend=backend,
        defer_threshold=args.defer_threshold,
        self_consistency_n=args.sc_n
    )


def classify_text(system, text: str, args) -> None:
    """Classify a single text and print result."""
    print(f"\n  {BOLD}Input:{RESET} {text[:120]}{'...' if len(text) > 120 else ''}")

    if args.normalize:
        from src.robustness import TextNormalizer
        normalized = TextNormalizer.normalize(text)
        if normalized != text:
            print(f"  {BOLD}Normalized:{RESET} {normalized[:120]}")

    result = system.classify(text, mechanism=args.mechanism,
                             normalize=args.normalize if args.mechanism != "B" else False)
    print_result(result, show_votes=(args.mechanism == "C"))

    if args.json:
        print("\nJSON output:")
        print(json.dumps({
            "label": result.label,
            "category": result.category,
            "confidence": result.confidence,
            "short_rationale": result.short_rationale,
            "latency_ms": result.latency_ms,
            "mechanism": result.mechanism
        }, indent=2))


def interactive_mode(system, args):
    """Run interactive classification loop."""
    print(BANNER)
    print(f"Mechanism: {args.mechanism} | Defer threshold: {args.defer_threshold}")
    print("Type text to classify. Commands: :quit :mechanism A/B/C :threshold 0.X\n")

    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not text:
            continue

        # Handle commands
        if text.lower() in (":quit", ":exit", ":q"):
            print("Goodbye!")
            break
        elif text.startswith(":mechanism "):
            args.mechanism = text.split()[1].upper()
            print(f"Switched to mechanism: {args.mechanism}")
            continue
        elif text.startswith(":threshold "):
            try:
                args.defer_threshold = float(text.split()[1])
                system.defer_threshold = args.defer_threshold
                print(f"Defer threshold set to: {args.defer_threshold}")
            except ValueError:
                print("Invalid threshold value.")
            continue

        classify_text(system, text, args)


def main():
    parser = argparse.ArgumentParser(
        description="CSE 528 — LLM-as-a-Judge Demo CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py "You are an idiot and should leave."
  python demo.py "I disagree with your opinion." --mechanism C
  python demo.py --interactive
  python demo.py "k1ll y0urself" --normalize --mechanism A
  python demo.py "Some text" --backend transformers --model_path google/gemma-2b-it
        """
    )
    parser.add_argument("text", nargs="?", help="Text to classify")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive classification mode")
    parser.add_argument("--mechanism", "-m", default="A", choices=["A", "B", "C"],
                        help="Decision mechanism (A=Direct, B=Log-likelihood, C=Self-Consistency)")
    parser.add_argument("--defer_threshold", "-t", type=float, default=0.6,
                        help="Confidence threshold below which DEFER is applied")
    parser.add_argument("--sc_n", type=int, default=5,
                        help="Number of samples for Self-Consistency (mechanism C)")
    parser.add_argument("--normalize", "-n", action="store_true",
                        help="Apply text normalization/deobfuscation before classification")
    parser.add_argument("--json", "-j", action="store_true",
                        help="Also print raw JSON output")
    parser.add_argument("--backend", default="mock",
                        choices=["transformers", "llama_cpp", "mock"],
                        help="Model backend")
    parser.add_argument("--model_path", default="google/gemma-2b-it",
                        help="Model path or HuggingFace model ID")
    parser.add_argument("--quantization", default="4bit",
                        choices=["none", "4bit", "8bit"])
    args = parser.parse_args()

    # Build system
    print("Loading moderation system...", end=" ", flush=True)
    system = build_system(args)
    print("Ready.")

    if args.interactive:
        interactive_mode(system, args)
    elif args.text:
        print(BANNER)
        classify_text(system, args.text, args)
    else:
        print("No text provided. Use --interactive for interactive mode or pass text as argument.")
        parser.print_help()


if __name__ == "__main__":
    main()
