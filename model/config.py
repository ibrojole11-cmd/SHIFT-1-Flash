from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 16_000
    max_seq_len: int = 1_024
    n_layer: int = 26
    n_head: int = 16
    d_model: int = 1_024
    d_ff: int = 4_096
    dropout: float = 0.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 260:
            raise ValueError("vocab_size must fit the special tokens and all 256 bytes")
        if min(self.n_layer, self.n_head, self.d_model, self.d_ff) <= 0 or self.max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2 and layer/head counts and dimensions must be positive")
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
