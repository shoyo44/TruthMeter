"""Data preparation, strict 3-way splitting, conflict injection, and multilingual helpers."""

from data_prep.conflict_injector import (
    inject_conflicts,
    perturb_caption_contradiction,
    perturb_text_contradiction,
)
from data_prep.loaders import (
    load_chartqa_unanswerable,
    load_en_hi_ta_parity,
    load_hotpotqa_distractor,
    load_squad_v2,
    load_vizwiz_vqa,
)
from data_prep.multilingual import SarvamTranslator, detect_text_language
from data_prep.splits import (
    SplitLeakageError,
    assert_allowed_splits,
    assert_disjoint_splits,
    stratified_three_way_split,
)

__all__ = [
    "SarvamTranslator",
    "SplitLeakageError",
    "assert_allowed_splits",
    "assert_disjoint_splits",
    "detect_text_language",
    "inject_conflicts",
    "load_chartqa_unanswerable",
    "load_en_hi_ta_parity",
    "load_hotpotqa_distractor",
    "load_squad_v2",
    "load_vizwiz_vqa",
    "perturb_caption_contradiction",
    "perturb_text_contradiction",
    "stratified_three_way_split",
]
