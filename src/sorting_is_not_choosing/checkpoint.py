"""Atomic append-only JSONL checkpoint store with crash recovery and phase indexing."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from pydantic import ValidationError

from sorting_is_not_choosing.schemas import TrialResult, TrialSpec

logger = logging.getLogger(__name__)


class TrialStore:
    """Thread-safe JSONL store for TrialResults keyed by `cache_key`."""

    def __init__(self, path: str | Path, retry_errors: bool = False) -> None:
        self.path = Path(path)
        self.retry_errors = retry_errors
        self._lock = threading.Lock()
        self._records: dict[str, TrialResult] = {}
        self.corrupt_lines_skipped: int = 0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = TrialResult.model_validate_json(line)
                except (ValidationError, ValueError) as exc:
                    self.corrupt_lines_skipped += 1
                    logger.warning("Skipping corrupt JSONL line %d in %s: %s", lineno, self.path, exc)
                    continue
                if self.retry_errors and rec.parse_status == "api_error":
                    continue
                self._records[rec.cache_key] = rec

    @property
    def cached_keys(self) -> set[str]:
        with self._lock:
            return set(self._records.keys())

    def get(self, cache_key: str) -> TrialResult | None:
        with self._lock:
            return self._records.get(cache_key)

    def all_results(self) -> list[TrialResult]:
        with self._lock:
            return list(self._records.values())

    def total_spent_usd(self) -> float:
        with self._lock:
            return sum(r.actual_cost_usd for r in self._records.values())

    def append(self, result: TrialResult) -> None:
        """Append one TrialResult atomically as a single flushed JSON line."""
        line = result.model_dump_json() + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            self._records[result.cache_key] = result


def write_trial_index(trials: list[TrialSpec], path: str | Path) -> None:
    """Persist scheduled `(trial_id, phase, cache_key, ...)` mapping so cross-phase cache hits resolve cleanly."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for tr in trials:
            fh.write(tr.model_dump_json() + "\n")


def load_trial_specs(path: str | Path) -> list[TrialSpec]:
    """Load TrialSpec manifest from JSONL."""
    p = Path(path)
    if not p.exists():
        return []
    specs: list[TrialSpec] = []
    with p.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line:
                specs.append(TrialSpec.model_validate_json(line))
    return specs
