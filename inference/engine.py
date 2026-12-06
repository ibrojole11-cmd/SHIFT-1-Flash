from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterator

import torch
from torch.nn import functional as F

from model import ModelConfig, SHIFT1Flash, count_parameters
from tokenizer import ByteBPETokenizer


@dataclass
class GenerationSettings:
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    max_new_tokens: int = 256
    stop_sequences: list[str] | None = None

    def validate(self, vocab_size: int, max_seq_len: int) -> None:
        if not 0.05 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.05 and 2.0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0 or self.top_k > vocab_size:
            raise ValueError(f"top_k must be between 0 and {vocab_size}")
        if not 1.0 <= self.repetition_penalty <= 2.0:
            raise ValueError("repetition_penalty must be between 1.0 and 2.0")
        if not 1 <= self.max_new_tokens <= 8192:
            raise ValueError("max_new_tokens must be between 1 and 8192")
        if self.stop_sequences is None:
            self.stop_sequences = []
        if len(self.stop_sequences) > 8 or any(len(item) > 128 for item in self.stop_sequences):
            raise ValueError("at most 8 stop sequences of up to 128 characters are supported")


class InferenceEngine:
    def __init__(self, checkpoint: str | Path | None = None, tokenizer_path: str | Path | None = None) -> None:
        self.checkpoint_path = Path(checkpoint).expanduser() if checkpoint else None
        self.tokenizer_path = Path(tokenizer_path).expanduser() if tokenizer_path else None
        self.model: SHIFT1Flash | None = None
        self.tokenizer: ByteBPETokenizer | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata: dict = {}
        self.error: str | None = None

    @property
    def available(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def status(self) -> dict:
        return {
            "available": self.available,
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "device": str(self.device),
            "parameters": count_parameters(self.model) if self.model is not None else None,
            "training_step": self.metadata.get("step"),
            "tokens_seen": self.metadata.get("tokens_seen"),
            "quality_validated": bool(self.metadata.get("quality_validated", False)),
            "error": self.error,
        }

    def load(self) -> dict:
        if self.checkpoint_path is None:
            raise FileNotFoundError("SHIFT1_CHECKPOINT is not configured")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint does not exist: {self.checkpoint_path}")
        tokenizer_path = self.tokenizer_path or self.checkpoint_path.parent / "tokenizer.json"
        config_path = self.checkpoint_path.parent / "model_config.json"
        if not tokenizer_path.is_file() or not config_path.is_file():
            raise FileNotFoundError("checkpoint directory must include tokenizer.json and model_config.json")
        config = ModelConfig.load(config_path)
        tokenizer = ByteBPETokenizer.load(tokenizer_path)
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError("checkpoint model configuration and tokenizer vocabulary do not match")
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if payload.get("format") != "shift1-checkpoint-v1":
            raise ValueError("unsupported SHIFT-1 checkpoint format")
        model = SHIFT1Flash(config)
        model.load_state_dict(payload["model"])
        model.eval()
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.metadata = {key: payload.get(key) for key in
                         ("step", "tokens_seen", "best_val_loss", "model_config")}
        self.error = None
        return self.status()

    def _distribution(self, logits: torch.Tensor, context: list[int], settings: GenerationSettings) -> torch.Tensor:
        scores = logits.float().clone()
        if settings.repetition_penalty != 1.0:
            for token in set(context):
                if scores[token] < 0:
                    scores[token] *= settings.repetition_penalty
                else:
                    scores[token] /= settings.repetition_penalty
        scores /= settings.temperature
        if settings.top_k:
            threshold = torch.topk(scores, min(settings.top_k, scores.numel())).values[-1]
            scores[scores < threshold] = -torch.inf
        if settings.top_p < 1.0:
            sorted_scores, sorted_indices = torch.sort(scores, descending=True)
            cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
            remove = cumulative - torch.softmax(sorted_scores, dim=-1) >= settings.top_p
            scores[sorted_indices[remove]] = -torch.inf
        return torch.softmax(scores, dim=-1)

    def stream(self, prompt: str, settings: GenerationSettings | None = None) -> Iterator[str]:
        if not self.available:
            raise RuntimeError("SHIFT-1-Flash checkpoint is unavailable; no external model is configured")
        assert self.model is not None and self.tokenizer is not None
        options = settings or GenerationSettings()
        options.validate(self.model.config.vocab_size, self.model.config.max_seq_len)
        input_ids = self.tokenizer.encode(prompt, add_bos=True)
        if not input_ids:
            input_ids = [self.tokenizer.BOS]
        input_ids = input_ids[-self.model.config.max_seq_len:]
        generated: list[int] = []
        stop_token_sequences = [self.tokenizer.encode(value) for value in options.stop_sequences or []]
        stop_token_sequences = [value for value in stop_token_sequences if value]
        max_stop_length = max((len(value) for value in stop_token_sequences), default=0)
        output_ids: list[int] = []
        emitted = ""
        with torch.inference_mode():
            for _ in range(options.max_new_tokens):
                context_ids = (input_ids + generated)[-self.model.config.max_seq_len:]
                tensor = torch.tensor([context_ids], dtype=torch.long, device=self.device)
                logits, _ = self.model(tensor)
                probabilities = self._distribution(logits[0, -1], input_ids + generated, options)
                next_token = int(torch.multinomial(probabilities, num_samples=1).item())
                if next_token == self.tokenizer.EOS:
                    break
                generated.append(next_token)
                output_ids.append(next_token)
                if any(len(generated) >= len(stop) and generated[-len(stop):] == stop for stop in stop_token_sequences):
                    output_ids = output_ids[:-len(stop)]
                    generated = generated[:-len(stop)]
                    break
                safe_length = len(output_ids) if max_stop_length == 0 else max(0, len(output_ids) - max_stop_length + 1)
                decoded = self.tokenizer.decode(output_ids[:safe_length])
                stable = decoded[:-1] if decoded.endswith("�") else decoded
                delta = stable[len(emitted):] if stable.startswith(emitted) else stable
                emitted = stable
                if delta:
                    yield delta
            final_text = self.tokenizer.decode(output_ids)
            if final_text.startswith(emitted):
                tail = final_text[len(emitted):]
            else:
                tail = final_text
            if tail:
                yield tail

    def generate(self, prompt: str, settings: GenerationSettings | None = None) -> str:
        return "".join(self.stream(prompt, settings))

    def model_info(self) -> dict:
        if self.model is None:
            return {"name": "SHIFT-1-Flash", "family": "SHIFT-1", **self.status()}
        return {
            "name": "SHIFT-1-Flash", "family": "SHIFT-1", "type": "decoder-only Transformer",
            "config": self.model.config.__dict__, **self.status(),
        }
