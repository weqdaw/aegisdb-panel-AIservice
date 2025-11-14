import csv
import json
from pathlib import Path
from typing import List, Tuple
import random

import pandas as pd

def load_texts_from_file(path: Path, text_column: str = "text") -> List[str]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if suffix == ".jsonl":
        lines = []
        with path.open("r", encoding="utf-8") as fp:
            for row in fp:
                row = row.strip()
                if not row:
                    continue
                obj = json.loads(row)
                if text_column in obj and isinstance(obj[text_column], str):
                    lines.append(obj[text_column])
        return lines

    if suffix in {".json"}:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [row[text_column] for row in data if text_column in row]

    if suffix in {".csv"}:
        df = pd.read_csv(path)
        if text_column not in df.columns:
            return []
        return [str(v) for v in df[text_column].dropna().astype(str)]

    if suffix in {".tsv"}:
        with path.open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp, delimiter="\t")
            return [row[text_column] for row in reader if row.get(text_column)]

    raise ValueError(f"Unsupported dataset format: {suffix}")

def train_val_split(texts: List[str], validation_percent: int) -> Tuple[List[str], List[str]]:
    if validation_percent <= 0:
        return texts, []
    ratio = min(max(validation_percent / 100, 0.05), 0.5)
    shuffled = texts[:]
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * (1 - ratio))
    return shuffled[:split_idx], shuffled[split_idx:]