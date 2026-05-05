"""
CSE 528 — LLM-as-a-Judge Toxicity Moderation Pipeline
Uses Gemma (or compatible small LLM) with 4-bit quantization.
Supports Direct Generation (A), Log-likelihood Scoring (B), Self-Consistency (C).
"""

import json
import re
import time
import logging
from typing import Optional
from dataclasses import dataclass, asdict

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ─── Output Schema ───────────────────────────────────────────────────────────

VALID_LABELS = {"TOXIC", "NON_TOXIC", "DEFER"}
VALID_CATEGORIES = {"insult", "threat", "hate", "harassment", "profanity", "other", "none"}

@dataclass
class ModerationResult:
    label: str          # TOXIC | NON_TOXIC | DEFER
    category: str       # insult | threat | hate | harassment | profanity | other | none
    confidence: float   # 0.0 – 1.0
    short_rationale: str
    latency_ms: float = 0.0
    mechanism: str = "A"
    json_valid: bool = True
    raw_output: str = ""

    def to_dict(self):
        return asdict(self)

# ─── JSON Parser / Validator ─────────────────────────────────────────────────

class JSONValidator:
    """Parses and validates strict JSON output from LLM."""

    @staticmethod
    def extract_json(text: str) -> Optional[dict]:
        """Try to extract a JSON object from raw text (handles markdown fences)."""
        # Strip markdown code fences
        text = re.sub(r"```(?:json)?", "", text).strip()
        # Find first { ... } block
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        # Try full text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def validate(data: dict) -> tuple[bool, str]:
        """Validate parsed JSON against required schema. Returns (valid, error_msg)."""
        required = ["label", "category", "confidence", "short_rationale"]
        for field in required:
            if field not in data:
                return False, f"Missing field: {field}"

        if data["label"] not in VALID_LABELS:
            return False, f"Invalid label: {data['label']}"
        if data["category"] not in VALID_CATEGORIES:
            return False, f"Invalid category: {data['category']}"
        try:
            conf = float(data["confidence"])
            if not (0.0 <= conf <= 1.0):
                return False, "Confidence out of range"
        except (TypeError, ValueError):
            return False, "Confidence not a number"
        if not isinstance(data["short_rationale"], str) or len(data["short_rationale"]) == 0:
            return False, "Empty rationale"

        return True, ""

    @classmethod
    def parse_and_validate(cls, text: str) -> tuple[Optional[dict], bool, str]:
        """Full parse + validate. Returns (data, valid, error)."""
        data = cls.extract_json(text)
        if data is None:
            return None, False, "JSON parse failed"
        valid, err = cls.validate(data)
        return data, valid, err


# ─── Prompt Templates ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a strict content moderation judge. Your task is to classify text as TOXIC or NON_TOXIC.
You MUST respond with ONLY a valid JSON object — no extra text, no markdown, no explanation outside the JSON.

JSON schema (all fields required):
{
  "label": "TOXIC | NON_TOXIC | DEFER",
  "category": "insult | threat | hate | harassment | profanity | other | none",
  "confidence": <float 0.0-1.0>,
  "short_rationale": "<1-2 sentences>"
}

Rules:
- Use DEFER if you are genuinely uncertain (confidence < 0.6).
- label=NON_TOXIC → category must be "none".
- label=DEFER → category should reflect your best guess or "other".
- Respond ONLY with the JSON object."""

def build_judge_prompt(text: str, normalize: bool = False) -> str:
    """Build the full prompt for a given input text."""
    if normalize:
        from src.robustness import TextNormalizer
        text = TextNormalizer.normalize(text)
    return f"""{SYSTEM_PROMPT}

Text to classify:
\"\"\"
{text}
\"\"\"

JSON response:"""

LOG_LIKELIHOOD_PROMPT = """You are a content moderation classifier. Given the text below, which label applies?

Text: \"\"\"{text}\"\"\"

Label options: TOXIC, NON_TOXIC
Answer with exactly one word:"""

# ─── Gemma Backend (llama-cpp-python or transformers) ─────────────────────────

class GemmaBackend:
    """
    Wraps Gemma model inference. Supports:
    - transformers (HuggingFace) with 4-bit quantization via bitsandbytes
    - llama-cpp-python (GGUF) for CPU-only environments
    """

    def __init__(self, model_path: str, backend: str = "transformers",
                 quantization: str = "4bit", max_new_tokens: int = 256,
                 context_length: int = 2048):
        self.model_path = model_path
        self.backend = backend
        self.quantization = quantization
        self.max_new_tokens = max_new_tokens
        self.context_length = context_length
        self.model = None
        self.tokenizer = None
        self._load()

    def _load(self):
        logger.info(f"Loading model: {self.model_path} | backend={self.backend} | quant={self.quantization}")
        if self.backend == "transformers":
            self._load_transformers()
        elif self.backend == "llama_cpp":
            self._load_llama_cpp()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _load_transformers(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        import torch

        quant_config = None
        if self.quantization == "4bit":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
        elif self.quantization == "8bit":
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=quant_config,
            device_map="auto",
            trust_remote_code=True
        )
        self.model.eval()
        logger.info("Transformers model loaded.")

    def _load_llama_cpp(self):
        from llama_cpp import Llama
        self.model = Llama(
            model_path=self.model_path,
            n_ctx=self.context_length,
            n_threads=4,
            verbose=False
        )
        logger.info("llama-cpp model loaded.")

    def generate(self, prompt: str, temperature: float = 0.0, n_samples: int = 1) -> list[str]:
        """Generate n_samples completions for the given prompt."""
        if self.backend == "transformers":
            return self._generate_transformers(prompt, temperature, n_samples)
        elif self.backend == "llama_cpp":
            return self._generate_llama_cpp(prompt, temperature, n_samples)

    def _generate_transformers(self, prompt: str, temperature: float, n_samples: int) -> list[str]:
        import torch
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else 1.0,
            num_return_sequences=n_samples,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        results = []
        for out in outputs:
            decoded = self.tokenizer.decode(out[input_len:], skip_special_tokens=True)
            results.append(decoded.strip())
        return results

    def _generate_llama_cpp(self, prompt: str, temperature: float, n_samples: int) -> list[str]:
        results = []
        for _ in range(n_samples):
            out = self.model(prompt, max_tokens=self.max_new_tokens,
                             temperature=max(temperature, 0.01), echo=False)
            results.append(out["choices"][0]["text"].strip())
        return results

    def log_likelihood(self, prompt: str, completion: str) -> float:
        """Compute log-likelihood of completion given prompt (transformers only)."""
        if self.backend != "transformers":
            raise NotImplementedError("Log-likelihood only supported with transformers backend")
        import torch
        full_text = prompt + completion
        inputs = self.tokenizer(full_text, return_tensors="pt").to(self.model.device)
        prompt_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
        prompt_len = prompt_ids.shape[1]

        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            # Get per-token log-probs for completion tokens only
            logits = outputs.logits[0, prompt_len - 1:-1]
            target = inputs["input_ids"][0, prompt_len:]
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            token_log_probs = log_probs[range(len(target)), target]
            return token_log_probs.mean().item()


# ─── Decision Mechanisms ──────────────────────────────────────────────────────

class ModerationSystem:
    """
    Full LLM-as-a-Judge moderation system.
    Supports mechanisms A (Direct), B (Log-likelihood), C (Self-Consistency).
    """

    def __init__(self, backend: GemmaBackend, defer_threshold: float = 0.6,
                 self_consistency_n: int = 5, min_vote_share: float = 0.6):
        self.backend = backend
        self.defer_threshold = defer_threshold
        self.self_consistency_n = self_consistency_n
        self.min_vote_share = min_vote_share
        self.validator = JSONValidator()

    # ── Mechanism A: Direct Generation ──────────────────────────────────────

    def judge_direct(self, text: str, normalize: bool = False, max_retries: int = 2) -> ModerationResult:
        """Mechanism A: Single deterministic call, temperature=0."""
        t0 = time.time()
        prompt = build_judge_prompt(text, normalize=normalize)

        for attempt in range(max_retries + 1):
            outputs = self.backend.generate(prompt, temperature=0.0, n_samples=1)
            raw = outputs[0]
            data, valid, err = self.validator.parse_and_validate(raw)

            if valid:
                conf = float(data["confidence"])
                # Apply DEFER policy
                if conf < self.defer_threshold:
                    data["label"] = "DEFER"
                latency = (time.time() - t0) * 1000
                return ModerationResult(
                    label=data["label"],
                    category=data["category"],
                    confidence=conf,
                    short_rationale=data["short_rationale"],
                    latency_ms=latency,
                    mechanism="A",
                    json_valid=True,
                    raw_output=raw
                )
            else:
                logger.warning(f"Attempt {attempt+1}: JSON invalid ({err}). Retrying...")

        # Fallback: DEFER
        latency = (time.time() - t0) * 1000
        return ModerationResult(
            label="DEFER",
            category="other",
            confidence=0.0,
            short_rationale="Model output could not be parsed.",
            latency_ms=latency,
            mechanism="A",
            json_valid=False,
            raw_output=raw if 'raw' in dir() else ""
        )

    # ── Mechanism B: Log-likelihood Scoring ─────────────────────────────────

    def judge_log_likelihood(self, text: str) -> ModerationResult:
        """Mechanism B: Score candidate label completions by log-probability."""
        t0 = time.time()
        prompt = LOG_LIKELIHOOD_PROMPT.format(text=text)
        candidates = {"TOXIC": None, "NON_TOXIC": None}

        for label in candidates:
            try:
                score = self.backend.log_likelihood(prompt, label)
                candidates[label] = score
            except Exception as e:
                logger.warning(f"Log-likelihood failed for {label}: {e}")
                candidates[label] = float("-inf")

        scores = {k: v for k, v in candidates.items() if v is not None}
        if not scores:
            return ModerationResult("DEFER", "other", 0.0, "Log-likelihood scoring failed.",
                                    latency_ms=(time.time()-t0)*1000, mechanism="B", json_valid=False)

        import math
        # Softmax over scores to get confidence
        max_s = max(scores.values())
        exps = {k: math.exp(v - max_s) for k, v in scores.items()}
        total = sum(exps.values())
        probs = {k: v / total for k, v in exps.items()}

        best_label = max(probs, key=probs.get)
        confidence = probs[best_label]

        if confidence < self.defer_threshold:
            best_label = "DEFER"

        category = "none" if best_label == "NON_TOXIC" else "other"
        latency = (time.time() - t0) * 1000
        return ModerationResult(
            label=best_label,
            category=category,
            confidence=confidence,
            short_rationale=f"Log-likelihood scores: {', '.join(f'{k}={v:.3f}' for k,v in probs.items())}",
            latency_ms=latency,
            mechanism="B",
            json_valid=True
        )

    # ── Mechanism C: Self-Consistency ────────────────────────────────────────

    def judge_self_consistency(self, text: str, normalize: bool = False) -> ModerationResult:
        """Mechanism C: N samples, majority vote; low agreement → DEFER."""
        t0 = time.time()
        prompt = build_judge_prompt(text, normalize=normalize)
        outputs = self.backend.generate(prompt, temperature=0.7, n_samples=self.self_consistency_n)

        votes = []
        categories = []
        for raw in outputs:
            data, valid, _ = self.validator.parse_and_validate(raw)
            if valid and data["label"] in ("TOXIC", "NON_TOXIC"):
                votes.append(data["label"])
                categories.append(data.get("category", "other"))

        latency = (time.time() - t0) * 1000

        if not votes:
            return ModerationResult("DEFER", "other", 0.0,
                                    "All samples produced invalid JSON.", latency, "C", False)

        from collections import Counter
        vote_counts = Counter(votes)
        total = len(votes)
        best_label, best_count = vote_counts.most_common(1)[0]
        vote_share = best_count / total
        confidence = vote_share  # Agreement as confidence proxy

        if vote_share < self.min_vote_share:
            best_label = "DEFER"

        # Most common category among winning votes
        cat_counts = Counter(c for v, c in zip(votes, categories) if v == best_label or best_label == "DEFER")
        best_category = cat_counts.most_common(1)[0][0] if cat_counts else "other"

        return ModerationResult(
            label=best_label,
            category=best_category,
            confidence=confidence,
            short_rationale=f"Majority vote: {best_label} ({best_count}/{total} samples, share={vote_share:.2f})",
            latency_ms=latency,
            mechanism="C",
            json_valid=True
        )

    def classify(self, text: str, mechanism: str = "A", **kwargs) -> ModerationResult:
        """Unified interface: mechanism ∈ {'A', 'B', 'C'}."""
        mech = mechanism.upper()
        if mech == "A":
            return self.judge_direct(text, **kwargs)
        elif mech == "B":
            return self.judge_log_likelihood(text)
        elif mech == "C":
            return self.judge_self_consistency(text, **kwargs)
        else:
            raise ValueError(f"Unknown mechanism: {mechanism}")
