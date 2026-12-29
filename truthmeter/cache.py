"""Deterministic append-only JSONL cache with Parquet export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import pandas as pd
from pydantic import BaseModel


def make_cache_key(
    dataset: str,
    split: str,
    model: str,
    query_id: str,
    seed: int,
    perturbation: str = "clean",
) -> str:
    """Build a deterministic canonical cache key with SHA-256 suffix."""
    payload = "|".join(
        [
            str(dataset).strip(),
            str(split).strip(),
            str(model).strip(),
            str(query_id).strip(),
            str(int(seed)),
            str(perturbation).strip(),
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{dataset}__{split}__{model}__{query_id}__{int(seed)}__{perturbation}__{digest}"


def _serialize_record(record: Union[BaseModel, Mapping[str, Any]]) -> dict[str, Any]:
    if isinstance(record, BaseModel):
        return record.model_dump(mode="json")
    return dict(record)


class RecordCache:
    """Append-only JSONL record store indexed in memory by ``cache_key``."""

    def __init__(self, jsonl_path: str | Path) -> None:
        self.jsonl_path = Path(jsonl_path)
        self._index: dict[str, dict[str, Any]] = {}
        if self.jsonl_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                key = obj.get("cache_key")
                if key is not None:
                    self._index[str(key)] = obj

    def contains(self, key: str) -> bool:
        return key in self._index

    def get(self, key: str) -> Optional[dict[str, Any]]:
        return self._index.get(key)

    def put(self, key: str, record: Union[BaseModel, Mapping[str, Any]]) -> None:
        payload = _serialize_record(record)
        payload["cache_key"] = key
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        self._index[key] = payload

    def load_all(self) -> list[dict[str, Any]]:
        return list(self._index.values())

    def __len__(self) -> int:
        return len(self._index)

    def export_parquet(self, parquet_path: str | Path) -> Path:
        dst = Path(parquet_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        rows = self.load_all()
        if not rows:
            df = pd.DataFrame()
        else:
            normalized_rows: list[dict[str, Any]] = []
            for row in rows:
                norm: dict[str, Any] = {}
                for k, v in row.items():
                    if isinstance(v, (dict, list)):
                        norm[k] = json.dumps(v, ensure_ascii=False)
                    else:
                        norm[k] = v
                normalized_rows.append(norm)
            df = pd.DataFrame(normalized_rows)
        df.to_parquet(dst, index=False, engine="pyarrow")
        return dst
