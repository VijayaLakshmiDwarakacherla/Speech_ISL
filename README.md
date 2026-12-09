# Speech-to-ISL Step 1: Natural Language to ISL Grammar Translator

A hybrid **English → Indian Sign Language (ISL) Gloss** translation system designed as the core linguistic stage for a full **Speech → ISL** pipeline:

```text
[Speech Audio] ──► [ASR (e.g. Whisper)] ──► [Text Normalizer] ──► [NL → ISL Grammar (This Repo)] ──► [Pose / Avatar / SiGML]
```

## Key ISL Grammar Rules Implemented

- **SVO → SOV Reordering**: `"I eat an apple"` → `I APPLE EAT`
- **Time-Topic Fronting**: `"I am going to school tomorrow"` → `TOMORROW I SCHOOL GO`
- **Copula & Article Omission**: `"She is a doctor"` / `"He is happy"` → `SHE DOCTOR`, `HE HAPPY`
- **WH-Question Movement**: `"What is your name?"` → `YOUR NAME WHAT [WH]`
- **Negation Placement**: `"I do not like coffee"` → `I COFFEE LIKE NOT [NEG]`
- **Yes/No & Imperative Markers**: `"Do you speak English?"` → `YOU ENGLISH SPEAK [YNQ]`
- **Lemmatization & ASR Resilience**: Handles lowercase, punctuation-free speech transcripts (`"whats your name"`, `"i dont know"`, `"im going tomorrow"`).

## Project Structure

- `src/isl_translator/normalization.py` — ASR-friendly text cleaning, contraction expansion, multi-word collapsing
- `src/isl_translator/lexicon.py` — Irregular verbs/nouns, ISL lexical tables, lemmatizer
- `src/isl_translator/parser.py` — Pure-Python clause/POS/dependency parser + optional `spaCy` backend
- `src/isl_translator/rules.py` — `ISLGrammarEngine` linguistic transformation rules
- `src/isl_translator/dataset_gen.py` — Parallel English ↔ ISL gloss generator + ASR noise augmentation
- `src/isl_translator/seq2seq.py` — PyTorch + `transformers` FLAN-T5 / T5 training & inference
- `src/isl_translator/translator.py` — Unified `HybridISLTranslator` (`rule`, `neural`, `hybrid` modes)
- `src/isl_translator/metrics.py` — Exact Match, Token F1, Gloss Error Rate (GER), Corpus BLEU

## Quickstart

### 1. Build the Starter Parallel Dataset

```bash
python scripts/build_dataset.py --size 2400 --output-dir data
```

This creates `data/train.jsonl`, `data/val.jsonl`, and `data/test.jsonl` combining curated gold pairs (`data/seed_gold_pairs.json`), balanced compositional templates, and ASR-style training variants.

### 2. Translate with the Rule Engine (Instant, Zero Downloads)

```bash
python scripts/translate.py "I am going to school tomorrow." --mode rule
python scripts/translate.py "whats your name" --mode rule --asr --json
```

(Or install the package in editable mode with `pip install -e . --no-deps --no-build-isolation` to use `isl-translate` / `python -m isl_translator.cli`.)

### 3. Evaluate Baseline Rule Engine

```bash
python scripts/evaluate.py --test-file data/test.jsonl --mode rule
```

### 4. Fine-Tune FLAN-T5 / T5 on Google Colab (Recommended)

1. Package the project on your PC:
   ```bash
   python scripts/package_for_colab.py
   ```
   This creates `isl_f_colab.zip`.
2. Open [notebooks/train_isl_colab.ipynb](notebooks/train_isl_colab.ipynb) in [Google Colab](https://colab.research.google.com/) (**Runtime → Change runtime type → T4 GPU**).
3. Run the cells to upload `isl_f_colab.zip` (or clone from GitHub / mount Drive), train `google/flan-t5-small`, evaluate `neural` & `hybrid` modes, and download `flan_t5_isl_best.zip`.
4. Extract `flan_t5_isl_best.zip` into `c:\Users\dpava\Downloads\ISL_f\` locally, then run:
   ```bash
   python scripts/translate.py "What is your name?" --mode hybrid --checkpoint checkpoints/flan-t5-isl/best
   ```

Or train directly on any local GPU machine (using the combined advanced splits):
```bash
python scripts/prepare_advanced_splits.py
python scripts/train_t5.py --train-file data/adv_train.jsonl --val-file data/adv_val.jsonl --model-name google/flan-t5-small --epochs 10 --batch-size 32
python scripts/evaluate.py --test-file data/adv_test.jsonl --mode hybrid --checkpoint checkpoints/flan-t5-isl/best
```

### 5. Launch the Signer Cross-Verification Web UI

```bash
python scripts/run_ui.py
```

Opens a simple terminal-style translator at `http://127.0.0.1:8765`. Enter English text to see the same translation diagnostics as the terminal command. The signer verification UI is available at `http://127.0.0.1:8765/verify`.

### 6. Run Tests

```bash
python -m pytest -v
```
