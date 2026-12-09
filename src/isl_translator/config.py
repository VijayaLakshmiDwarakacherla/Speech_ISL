"""Configuration dataclasses for ISL grammar rules, dataset creation, and Seq2Seq training."""

from dataclasses import dataclass, field


@dataclass
class GrammarConfig:
    """Controls how English sentences are transformed into ISL gloss sequences."""

    include_non_manual_markers: bool = True
    include_tense_markers: bool = True
    include_aspect_markers: bool = True
    keep_spatial_prepositions: bool = True
    keep_polite_markers: bool = True
    adjectives_after_noun: bool = False
    uppercase_gloss: bool = True
    use_spacy_if_available: bool = True
    spacy_model: str = "en_core_web_sm"


@dataclass
class Seq2SeqConfig:
    """Hyperparameters and paths for training/evaluating the T5/FLAN-T5 translator."""

    model_name: str = "google/flan-t5-small"
    task_prefix: str = "translate English to ISL gloss: "
    max_source_length: int = 96
    max_target_length: int = 96
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    num_epochs: int = 8
    warmup_ratio: float = 0.1
    seed: int = 42
    output_dir: str = "checkpoints/flan-t5-isl"
    num_beams: int = 4
    device: str = "auto"


@dataclass
class DatasetConfig:
    """Configuration for parallel English-to-ISL dataset generation."""

    seed: int = 42
    target_size: int = 2400
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    output_dir: str = "data"
    include_asr_variants: bool = True
    grammar: GrammarConfig = field(default_factory=GrammarConfig)
