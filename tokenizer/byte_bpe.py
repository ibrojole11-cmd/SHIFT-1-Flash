from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
import re
from typing import Iterable


class ByteBPETokenizer:
    """A trainable byte-level BPE tokenizer with complete UTF-8 byte coverage.

    BPE training updates only pair counts touched by each merge. The training
    corpus is weighted by pre-tokenized word frequency and merge ties are stable.
    """

    PAD, UNK, BOS, EOS = 0, 1, 2, 3
    BYTE_OFFSET = 4
    BASE_VOCAB_SIZE = BYTE_OFFSET + 256
    _pieces = re.compile(r"\s+|[\w]+|[^\w\s]", re.UNICODE)

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._merge_ids = {
            pair: self.BASE_VOCAB_SIZE + rank for rank, pair in enumerate(self.merges)
        }
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB_SIZE + len(self.merges)

    @property
    def special_tokens(self) -> dict[str, int]:
        return {"<pad>": self.PAD, "<unk>": self.UNK, "<bos>": self.BOS, "<eos>": self.EOS}

    def fit(self, texts: Iterable[str], vocab_size: int = 2_048, min_pair_frequency: int = 2) -> "ByteBPETokenizer":
        if vocab_size < self.BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {self.BASE_VOCAB_SIZE}")
        if min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be positive")
        words: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for piece in self._pieces.findall(text):
                words[tuple(byte + self.BYTE_OFFSET for byte in piece.encode("utf-8"))] += 1

        @dataclass(eq=False, slots=True)
        class Node:
            token: int
            previous: "Node | None"
            following: "Node | None"
            word_index: int
            position: int
            weight: int
            alive: bool = True

        pair_nodes: dict[tuple[int, int], set[Node]] = {}
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_versions: Counter[tuple[int, int]] = Counter()
        heap: list[tuple[int, tuple[int, int], int]] = []

        def register(pair: tuple[int, int], node: Node, add: bool) -> None:
            occurrences = pair_nodes.setdefault(pair, set())
            if add:
                if node in occurrences:
                    return
                occurrences.add(node)
                pair_counts[pair] += node.weight
            else:
                if node not in occurrences:
                    return
                occurrences.remove(node)
                pair_counts[pair] -= node.weight
                if pair_counts[pair] <= 0:
                    pair_counts.pop(pair, None)
            pair_versions[pair] += 1
            if pair in pair_counts:
                heapq.heappush(heap, (-pair_counts[pair], pair, pair_versions[pair]))

        for word_index, (word, weight) in enumerate(words.items()):
            previous = None
            chain: list[Node] = []
            for position, token in enumerate(word):
                node = Node(token, previous, None, word_index, position, weight)
                if previous is not None:
                    previous.following = node
                    register((previous.token, node.token), previous, True)
                chain.append(node)
                previous = node

        merges: list[tuple[int, int]] = []
        while len(merges) < vocab_size - self.BASE_VOCAB_SIZE and heap:
            while heap:
                negative_count, pair, version = heapq.heappop(heap)
                if pair_versions[pair] == version and pair_counts.get(pair, 0) == -negative_count:
                    break
            else:
                break
            frequency = -negative_count
            if frequency < min_pair_frequency:
                break
            merges.append(pair)
            merged_id = self.BASE_VOCAB_SIZE + len(merges) - 1
            left_token, right_token = pair
            occurrences = sorted(pair_nodes.get(pair, ()), key=lambda node: (node.word_index, node.position))
            for left in occurrences:
                right = left.following
                if not left.alive or right is None or not right.alive:
                    continue
                if left.token != left_token or right.token != right_token:
                    continue
                before, after = left.previous, right.following
                register(pair, left, False)
                if before is not None:
                    register((before.token, left.token), before, False)
                if after is not None:
                    register((right.token, after.token), right, False)
                left.token = merged_id
                left.following = after
                if after is not None:
                    after.previous = left
                right.alive = False
                right.previous = None
                right.following = None
                if before is not None:
                    register((before.token, merged_id), before, True)
                if after is not None:
                    register((merged_id, after.token), left, True)
        self.merges = merges
        self._merge_ids = {
            pair: self.BASE_VOCAB_SIZE + rank for rank, pair in enumerate(merges)
        }
        self._merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        return self

    def _encode_piece(self, piece: str) -> list[int]:
        tokens = [byte + self.BYTE_OFFSET for byte in piece.encode("utf-8")]
        if not tokens or not self.merges:
            return tokens
        previous = [index - 1 for index in range(len(tokens))]
        following = [index + 1 if index + 1 < len(tokens) else -1 for index in range(len(tokens))]
        alive = [True] * len(tokens)
        heap: list[tuple[int, int, int]] = []

        def add_candidate(left_index: int) -> None:
            if left_index < 0 or not alive[left_index]:
                return
            right_index = following[left_index]
            if right_index < 0:
                return
            rank = self._merge_ranks.get((tokens[left_index], tokens[right_index]))
            if rank is not None:
                heapq.heappush(heap, (rank, left_index, right_index))

        for index in range(len(tokens) - 1):
            add_candidate(index)
        while heap:
            rank, left, right = heapq.heappop(heap)
            if not alive[left] or not alive[right] or following[left] != right:
                continue
            merge = self.merges[rank]
            if (tokens[left], tokens[right]) != merge:
                continue
            merged_id = self._merge_ids[merge]
            before, after = previous[left], following[right]
            tokens[left] = merged_id
            alive[right] = False
            following[left] = after
            if after >= 0:
                previous[after] = left
            if before >= 0:
                add_candidate(before)
            add_candidate(left)
        output: list[int] = []
        index = 0
        while index >= 0:
            output.append(tokens[index])
            index = following[index]
        return output

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        tokens: list[int] = [self.BOS] if add_bos else []
        for piece in self._pieces.findall(text):
            tokens.extend(self._encode_piece(piece))
        if add_eos:
            tokens.append(self.EOS)
        return tokens

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        data = bytearray()
        for token in token_ids:
            token = int(token)
            if token in (self.PAD, self.UNK, self.BOS, self.EOS):
                if not skip_special_tokens:
                    marker = {self.PAD: "<pad>", self.UNK: "<unk>", self.BOS: "<bos>", self.EOS: "<eos>"}[token]
                    data.extend(marker.encode("utf-8"))
                continue
            if self.BYTE_OFFSET <= token < self.BASE_VOCAB_SIZE:
                data.append(token - self.BYTE_OFFSET)
                continue
            merge_index = token - self.BASE_VOCAB_SIZE
            if merge_index < 0 or merge_index >= len(self.merges):
                raise ValueError(f"token id {token} is outside vocabulary size {self.vocab_size}")
            # Merge ids are built from earlier ids. Expand iteratively to avoid
            # recursion depth issues on long byte strings.
            stack = [token]
            while stack:
                current = stack.pop()
                if current < self.BASE_VOCAB_SIZE:
                    if self.BYTE_OFFSET <= current < self.BASE_VOCAB_SIZE:
                        data.append(current - self.BYTE_OFFSET)
                    elif not skip_special_tokens and current == self.UNK:
                        data.extend("�".encode("utf-8"))
                    continue
                pair = self.merges[current - self.BASE_VOCAB_SIZE]
                stack.append(pair[1])
                stack.append(pair[0])
        return data.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "shift1-byte-bpe-v1",
            "special_tokens": self.special_tokens,
            "byte_offset": self.BYTE_OFFSET,
            "merges": [list(pair) for pair in self.merges],
        }
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "shift1-byte-bpe-v1":
            raise ValueError("unsupported tokenizer format")
        if payload.get("byte_offset") != cls.BYTE_OFFSET:
            raise ValueError("tokenizer byte offset does not match this implementation")
        if payload.get("special_tokens") != {"<pad>": cls.PAD, "<unk>": cls.UNK, "<bos>": cls.BOS, "<eos>": cls.EOS}:
            raise ValueError("tokenizer special tokens do not match this implementation")
        return cls([tuple(map(int, pair)) for pair in payload["merges"]])
