"""PyTorch + HuggingFace Transformers Seq2Seq (T5 / FLAN-T5 / mT5) training and inference."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from isl_translator.config import Seq2SeqConfig
from isl_translator.metrics import evaluate_predictions


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve torch.device from preference ('auto', 'cpu', 'cuda', 'mps')."""
    if device_pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_pref)


def load_jsonl_pairs(path: str | Path) -> list[dict[str, Any]]:
    """Read parallel records from a JSONL file."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ISLParallelDataset(Dataset):
    """PyTorch Dataset wrapping English -> ISL gloss pairs."""

    def __init__(self, rows: list[dict[str, Any]], task_prefix: str) -> None:
        self.sources = [task_prefix + r["english"].strip() for r in rows]
        self.targets = [r["isl_gloss"].strip() for r in rows]

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.sources[idx], self.targets[idx]


def _make_collate_fn(tokenizer, max_source_len: int, max_target_len: int):
    def collate(batch: list[tuple[str, str]]) -> dict[str, torch.Tensor]:
        sources, targets = zip(*batch)
        model_inputs = tokenizer(
            list(sources),
            max_length=max_source_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        labels = tokenizer(
            text_target=list(targets),
            max_length=max_target_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels
        return model_inputs

    return collate


class T5ISLPredictor:
    """Inference wrapper around a fine-tuned T5/FLAN-T5 ISL gloss checkpoint."""

    def __init__(self, model_dir: str | Path, config: Seq2SeqConfig | None = None) -> None:
        self.config = config or Seq2SeqConfig()
        self.device = resolve_device(self.config.device)
        self.model_dir = str(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []
        prefixed = [self.config.task_prefix + s.strip() for s in sentences]
        enc = self.tokenizer(
            prefixed,
            max_length=self.config.max_source_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        out_ids = self.model.generate(
            **enc,
            max_new_tokens=self.config.max_target_length,
            num_beams=self.config.num_beams,
        )
        return [self.tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in out_ids]

    def predict(self, sentence: str) -> str:
        return self.predict_batch([sentence])[0]


def train_seq2seq(
    train_path: str | Path,
    val_path: str | Path,
    config: Seq2SeqConfig | None = None,
    max_train_samples: int | None = None,
) -> dict[str, Any]:
    """Fine-tune a T5/FLAN-T5 model on parallel English -> ISL gloss JSONL files."""
    cfg = config or Seq2SeqConfig()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = resolve_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    best_dir = out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl_pairs(train_path)
    val_rows = load_jsonl_pairs(val_path)
    if max_train_samples is not None:
        train_rows = train_rows[:max_train_samples]

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name).to(device)

    train_ds = ISLParallelDataset(train_rows, cfg.task_prefix)
    collate_fn = _make_collate_fn(tokenizer, cfg.max_source_length, cfg.max_target_length)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = max(1, len(train_loader) * cfg.num_epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history: list[dict[str, Any]] = []
    best_bleu = -1.0

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))

        # Validation generation
        model.eval()
        val_sources = [r["english"] for r in val_rows]
        val_refs = [r["isl_gloss"] for r in val_rows]
        val_preds: list[str] = []
        with torch.no_grad():
            for start in range(0, len(val_sources), cfg.batch_size):
                chunk = [cfg.task_prefix + s for s in val_sources[start : start + cfg.batch_size]]
                enc = tokenizer(
                    chunk,
                    max_length=cfg.max_source_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                gen = model.generate(
                    **enc,
                    max_new_tokens=cfg.max_target_length,
                    num_beams=cfg.num_beams,
                )
                val_preds.extend(tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen)

        metrics = evaluate_predictions(val_preds, val_refs)
        epoch_record = {"epoch": epoch, "train_loss": round(avg_loss, 4), **metrics}
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{cfg.num_epochs} | "
            f"loss={avg_loss:.4f} | "
            f"val_em={metrics['exact_match']:.4f} | "
            f"val_f1={metrics['token_f1']:.4f} | "
            f"val_ger={metrics['gloss_error_rate']:.4f} | "
            f"val_bleu={metrics['bleu']:.2f}",
            flush=True,
        )

        if metrics["bleu"] >= best_bleu:
            best_bleu = metrics["bleu"]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    summary = {
        "model_name": cfg.model_name,
        "device": str(device),
        "best_val_bleu": best_bleu,
        "best_checkpoint": str(best_dir),
        "history": history,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
