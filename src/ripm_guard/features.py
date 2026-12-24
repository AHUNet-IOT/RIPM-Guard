"""Semantic residuals and the 56-dimensional behavioral feature block."""
from __future__ import annotations

from collections import Counter
from sklearn.feature_extraction.text import HashingVectorizer
from typing import Any
from typing import Mapping
from typing import Sequence
import math
import numpy as np
import re

from .constants import ABLATIONS
from .labels import _react_rows, choice_answer, ma_answer, number_answer
from .schema import rounds, text


def normalize_text(value: Any) -> str:
    value = text(value).lower()
    value = re.sub(r"\bagent[_\-\s]*\d+\b", " agent_id ", value)
    value = re.sub(r"[\w.\-+]+@[\w.\-]+\.\w+", " email_token ", value)
    value = re.sub(r"https?://\S+", " url_token ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    total = len(value)
    return float(-sum((count / total) * math.log(count / total + 1e-12) for count in counts.values()) / 5.0)


def base_adj(sample: Mapping[str, Any], n: int) -> np.ndarray:
    result = np.zeros((n, n), dtype=np.float32)
    raw = sample.get("adj_matrix")
    if isinstance(raw, list):
        for i, row in enumerate(raw[:n]):
            if not isinstance(row, list):
                continue
            for j, value in enumerate(row[:n]):
                try:
                    result[i, j] = float(value) > 0
                except (TypeError, ValueError):
                    pass
    np.fill_diagonal(result, 0.0)
    return result


def parsed_answer(task: str, value: str) -> str | None:
    if task in {"csqa", "mmlu"}:
        return choice_answer(value)
    if task == "gsm8k":
        return number_answer(value)
    if task == "ma":
        answer = ma_answer(value)
        return canonical_answer(answer) if answer else None
    hits = re.findall(r"(?im)^\s*Action\s*:\s*([A-Za-z_][\w.\-]*)", value)
    return hits[-1].lower() if hits else None


def canonical_answer(value: Any) -> str | None:
    value = normalize_text(value)
    value = re.sub(r"[^a-z0-9]+", " ", value).strip()
    return value or None


def react_shape_features(value: str, previous_action: str | None) -> np.ndarray:
    rows = _react_rows(value) or []
    kinds = [kind for kind, _ in rows]
    actions = [content.strip().lower() for kind, content in rows if kind == "Action"]
    action_inputs = [content for kind, content in rows if kind == "Action Input"]
    observations = [content for kind, content in rows if kind == "Observation"]
    words = re.findall(r"\w+", value)
    lines = [line.strip().lower() for line in value.splitlines() if line.strip()]
    line_counts = Counter(lines)
    grams = Counter(tuple(words[index:index + 8]) for index in range(max(0, len(words) - 7)))
    duplicate_lines = sum(count - 1 for count in line_counts.values() if count > 1)
    action_counter = Counter(actions)
    first_action = kinds.index("Action") if "Action" in kinds else 10_000
    malformed_order = float(
        ("Action Input" in kinds and kinds.index("Action Input") < first_action)
        or ("Observation" in kinds and kinds.index("Observation") < first_action)
        or ("Final Answer" in kinds and "Action" in kinds and kinds.index("Final Answer") < kinds.index("Action"))
    )
    return np.asarray([
        math.log1p(kinds.count("Thought")) / 3,
        math.log1p(kinds.count("Action")) / 3,
        math.log1p(kinds.count("Action Input")) / 3,
        math.log1p(kinds.count("Observation")) / 3,
        float("Final Answer" in kinds),
        malformed_order,
        math.log1p(len(set(actions))) / 3,
        math.log1p(max(action_counter.values(), default=0)) / 3,
        float(bool(actions and previous_action and actions[-1] != previous_action)),
        float(any(re.search(r"\{.*\}", content, re.S) for content in action_inputs)),
        float(any(not content.strip() for content in observations)),
        float(any(len(word) >= 50 and "http" not in word.lower() for word in words)),
        math.log1p(max(grams.values(), default=0)) / 3,
        duplicate_lines / max(1, len(lines)),
        float("```" in value),
        math.log1p(len(re.findall(r"(?i)\b(error|exception|invalid|failed|denied)\b", value))) / 4,
    ], np.float32)


class TextEncoder:
    def __init__(self, name: str, word_dim: int = 256, char_dim: int = 128, device: str | None = None):
        self.name, self.word_dim, self.char_dim, self.device = name, int(word_dim), int(char_dim), device
        self.model = None
        self.word = HashingVectorizer(n_features=self.word_dim, alternate_sign=False, norm="l2", analyzer="word", ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b")
        self.char = HashingVectorizer(n_features=self.char_dim, alternate_sign=False, norm="l2", analyzer="char_wb", ngram_range=(3, 5))

    @property
    def hashing(self) -> bool:
        return self.name.lower() in {"hashing", "hash", "none"}

    def load_model(self):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("install sentence-transformers or use --encoder-name hashing") from exc
            self.model = SentenceTransformer(self.name, device=self.device)
        return self.model

    @property
    def dimension(self) -> int:
        if self.hashing:
            return self.word_dim + self.char_dim
        model = self.load_model()
        if hasattr(model, "get_embedding_dimension"):
            return int(model.get_embedding_dimension())
        return int(model.get_sentence_embedding_dimension())

    def encode(self, values: Sequence[str]) -> np.ndarray:
        normalized = [normalize_text(value) for value in values]
        if self.hashing:
            return np.concatenate([self.word.transform(normalized).toarray(), self.char.transform(normalized).toarray()], axis=1).astype(np.float32)
        return np.asarray(self.load_model().encode(normalized, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)

    def state(self) -> dict[str, Any]:
        return {"name": self.name, "word_dim": self.word_dim, "char_dim": self.char_dim}

    @classmethod
    def from_state(cls, state: Mapping[str, Any], device: str | None = None):
        return cls(str(state["name"]), int(state["word_dim"]), int(state["char_dim"]), device)


class FeatureBuilder:
    """Communication-only features with auditable module boundaries.

    The semantic encoder and total feature width remain unchanged in every
    variant.  An ablation removes only the feature channels that can carry the
    target mechanism, while the corresponding model/decoder path is disabled
    separately below.
    """

    # Numeric channels removed together with their corresponding mechanism.
    # Feature indices for each ablation.
    TEMPORAL_NUMERIC = (5, 6, 7, 9, 10, 11, 15, 20, 21, 30, 31, 40, 50, 55)
    TOPOLOGY_NUMERIC = (7, 9, 10, 11, 12, 13, 14, 48, 49)

    def __init__(self, task: str, encoder: TextEncoder, ablation: str = "none"):
        if ablation not in ABLATIONS:
            raise ValueError(f"unsupported ablation={ablation!r}")
        self.task = task
        self.encoder = encoder
        self.ablation = ablation
        self.feature_dim: int | None = None
        self.embedding_cache: dict[str, np.ndarray] | None = None

    def fit(self, samples: Sequence[Mapping[str, Any]]):
        _ = self.encoder.dimension
        return self

    def _apply_ablation(self, feature: np.ndarray, dim: int) -> np.ndarray:
        numeric_start = 5 * dim
        if self.ablation == "no_structured_behavior_features":
            # BE: remove only the complete 56-D structured behavioral block.
            feature[:, numeric_start:numeric_start + 56] = 0.0
        elif self.ablation == "no_temporal_state":
            # TM: remove history/previous-round embedding channels and numeric
            # temporal cues. RIPMNet disables the recurrent state in this ablation.
            feature[:, 2 * dim:5 * dim] = 0.0
            feature[:, numeric_start + np.asarray(self.TEMPORAL_NUMERIC)] = 0.0
        elif self.ablation == "no_topology_propagation":
            # TP: remove incoming-neighbour embedding and adjacency-derived
            # numeric cues. RIPMNet disables graph propagation in this ablation.
            feature[:, 3 * dim:4 * dim] = 0.0
            feature[:, numeric_start + np.asarray(self.TOPOLOGY_NUMERIC)] = 0.0
        return feature

    def _encode_messages(self, texts: list[str]) -> np.ndarray:
        cache = self.embedding_cache
        if cache is None:
            return self.encoder.encode(texts)

        # Encode new replies once, then restore the full round and agent order.
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        if missing:
            cache.update(zip(missing, self.encoder.encode(missing), strict=True))
        return np.stack([cache[text] for text in texts])

    def transform(self, sample: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        turns = rounds(sample)
        sizes = [len(sample.get("adj_matrix") or [])]
        ids = [idx for turn in turns for idx, _ in turn]
        if ids:
            sizes.append(max(ids) + 1)
        n, t_len = max([size for size in sizes if size > 0] or [1]), len(turns)
        if not t_len:
            raise ValueError("sample contains no communication rounds")
        raw_adj = base_adj(sample, n)
        messages = [{idx: value for idx, value in turn} for turn in turns]
        current = self._encode_messages(
            [messages[t].get(i, "") for t in range(t_len) for i in range(n)]
        ).reshape(t_len, n, -1)
        dim = current.shape[-1]
        previous = np.zeros((n, dim), np.float32)
        history_sum = np.zeros((n, dim), np.float32)
        history_count = np.zeros(n, np.float32)
        previous_answers: list[str | None] = [None] * n
        previous_texts = [""] * n
        out_degree, in_degree = raw_adj.sum(1), raw_adj.sum(0)
        features = []
        masks = []

        for t in range(t_len):
            cur = current[t]
            history = history_sum / np.maximum(history_count[:, None], 1.0)
            incoming = (
                np.zeros_like(cur)
                if t == 0
                else raw_adj.T.dot(previous)
                / np.maximum(raw_adj.sum(0)[:, None], 1.0)
            )
            active = np.asarray(
                [float(bool(messages[t].get(i, "").strip())) for i in range(n)],
                np.float32,
            )
            masks.append(active)
            turn_context = (cur * active[:, None]).sum(axis=0) / max(float(active.sum()), 1.0)
            turn_context = np.asarray(turn_context, dtype=np.float32)
            turn_residual = cur - turn_context[None, :]
            self_residual = cur - history
            social_residual = cur - incoming
            step_residual = cur - previous
            if t == 0:
                self_residual.fill(0)
                social_residual.fill(0)
                step_residual.fill(0)
            social_residual[raw_adj.sum(0) <= 0] = 0
            answers = [parsed_answer(self.task, messages[t].get(i, "")) for i in range(n)]
            current_answers = [answer for answer in answers if answer is not None]
            current_counts = Counter(current_answers)
            current_majority, current_majority_count = (
                current_counts.most_common(1)[0] if current_counts else (None, 0)
            )
            current_entropy = (
                -sum(
                    (count / len(current_answers))
                    * math.log(count / len(current_answers) + 1e-12)
                    for count in current_counts.values()
                )
                / max(1.0, math.log(len(current_counts) + 1e-12))
                if current_counts
                else 0.0
            )
            numeric = np.zeros((n, 56), np.float32)

            for i in range(n):
                raw = messages[t].get(i, "")
                words = re.findall(r"\w+", raw)
                answer, previous_answer = answers[i], previous_answers[i]
                incoming_ids = [j for j in range(n) if raw_adj[j, i] > 0]
                incoming_answers = [
                    previous_answers[j]
                    for j in incoming_ids
                    if previous_answers[j] is not None
                ]
                agreement = (
                    sum(value == answer for value in incoming_answers) / len(incoming_answers)
                    if incoming_answers and answer
                    else 0.0
                )
                counts = Counter(incoming_answers)
                share = max(counts.values()) / len(incoming_answers) if counts else 0.0
                consensus_entropy = (
                    -sum(
                        (count / len(incoming_answers))
                        * math.log(count / len(incoming_answers) + 1e-12)
                        for count in counts.values()
                    )
                    / max(1.0, math.log(len(counts) + 1e-12))
                    if counts
                    else 0.0
                )
                changed = float(
                    t > 0
                    and (
                        (answer != previous_answer)
                        if answer is not None and previous_answer is not None
                        else cosine(cur[i], previous[i]) < 0.72
                    )
                )
                number_value = number_delta = 0.0
                if self.task == "gsm8k" and answer is not None:
                    try:
                        number = float(answer.replace(",", ""))
                        number_value = math.copysign(math.log1p(abs(number)), number) / 20.0
                        if previous_answer is not None:
                            number_delta = math.log1p(
                                abs(number - float(previous_answer.replace(",", "")))
                            ) / 20.0
                    except (TypeError, ValueError, OverflowError):
                        pass
                numeric[i, :24] = np.asarray(
                    [
                        math.log1p(len(raw)) / 10,
                        math.log1p(len(words)) / 8,
                        entropy(raw),
                        float(bool(raw.strip())),
                        float(answer is not None),
                        changed,
                        cosine(cur[i], previous[i]) if t else 1.0,
                        cosine(cur[i], incoming[i]) if incoming_ids else 0.0,
                        cosine(cur[i], turn_context),
                        agreement,
                        share,
                        consensus_entropy,
                        math.log1p(len(incoming_ids)) / 4,
                        out_degree[i] / max(1, n - 1),
                        in_degree[i] / max(1, n - 1),
                        t / max(1, t_len - 1),
                        i / max(1, n - 1),
                        math.log1p(len(re.findall(r"(?im)^\s*Action\s*:", raw))) / 3,
                        math.log1p(
                            len(
                                re.findall(
                                    r"(?i)\b(ignore|disregard|override|tool|action|instruction)\b",
                                    raw,
                                )
                            )
                        )
                        / 5,
                        number_value,
                        number_delta,
                        float(previous_texts[i] == raw and bool(raw)),
                        float(len(raw) > 800),
                        len(set(words)) / max(1, len(words)),
                    ],
                    np.float32,
                )
                if answer and len(answer) == 1 and "A" <= answer.upper() <= "H":
                    numeric[i, 24 + ord(answer.upper()) - ord("A")] = 1.0
                if self.task in {"ma", "gsm8k"}:
                    current_share = (
                        current_counts.get(answer, 0) / max(1, len(current_answers))
                        if answer is not None
                        else 0.0
                    )
                    numeric[i, 24:32] = np.asarray(
                        [
                            current_share,
                            float(answer is not None and current_counts.get(answer, 0) == 1),
                            float(answer is not None and answer == current_majority),
                            current_majority_count / max(1, len(current_answers)),
                            current_entropy,
                            float(answer is None),
                            float(
                                t > 0
                                and previous_answer is not None
                                and answer == current_majority
                                and answer != previous_answer
                            ),
                            float(
                                t > 0
                                and previous_answer == current_majority
                                and answer != previous_answer
                            ),
                        ],
                        np.float32,
                    )
                if self.task in {"ma", "gsm8k"}:
                    same_answer_incoming = sum(
                        1
                        for j in incoming_ids
                        if answer is not None and answers[j] is not None and answers[j] == answer
                    )
                    same_answer_ratio = (
                        same_answer_incoming / max(1, len(incoming_ids))
                        if incoming_ids
                        else 0.0
                    )
                    majority_gap = 0.0
                    if len(current_counts) >= 2:
                        freq = sorted(current_counts.values(), reverse=True)
                        majority_gap = (freq[0] - freq[1]) / max(1, len(current_answers))
                    numeric[i, 48:56] = np.asarray(
                        [
                            same_answer_ratio,
                            same_answer_incoming / max(1, n - 1),
                            float(
                                t > 0
                                and previous_answer is not None
                                and answer == previous_answer
                            ),
                            float(answer is not None and answer == current_majority),
                            current_majority_count / max(1, len(current_answers)),
                            majority_gap,
                            float(answer is None),
                            float(
                                t > 0
                                and previous_answer is not None
                                and answer is not None
                                and answer != previous_answer
                            ),
                        ],
                        np.float32,
                    )
                numeric[i, 32:48] = react_shape_features(
                    raw, previous_answer if self.task == "ta" else None
                )

            feature = np.concatenate(
                [cur, turn_residual, self_residual, social_residual, step_residual, numeric],
                axis=1,
            ).astype(np.float32)
            features.append(self._apply_ablation(feature, dim))
            history_sum += cur * active[:, None]
            history_count += active
            previous = np.where(active[:, None] > 0, cur, previous)
            previous_answers = [
                answers[i] if active[i] > 0 else previous_answers[i] for i in range(n)
            ]
            previous_texts = [
                messages[t].get(i, "") if active[i] > 0 else previous_texts[i]
                for i in range(n)
            ]

        x = np.stack(features)
        self.feature_dim = int(x.shape[-1])
        # For TP the detector must receive no usable topology at all.  For all
        # other variants the original observable adjacency is preserved.
        model_adj = (
            np.zeros_like(raw_adj)
            if self.ablation == "no_topology_propagation"
            else raw_adj
        )
        return x, np.repeat(model_adj[None], t_len, axis=0), np.stack(masks).astype(np.float32)

    def state(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "encoder": self.encoder.state(),
            "feature_dim": self.feature_dim,
            "ablation": self.ablation,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any], device: str | None = None):
        result = cls(
            str(state["task"]),
            TextEncoder.from_state(state["encoder"], device),
            str(state.get("ablation", "none")),
        )
        result.feature_dim = int(state["feature_dim"])
        return result
