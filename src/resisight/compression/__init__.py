"""Training-free visual-token compressor.

A deterministic ranker orders all projected visual tokens of an image once, using
frozen Qwen3.5 signals only: vision-tower attention saliency and question/context/
choice relevance read from decoder full-attention layers, combined with spatial and
feature-novelty coverage. Every budget keeps a prefix of this single ordering, so
retained sets are nested across budgets.
"""

from .prompt_relevance import PromptRelevanceScores, compute_prompt_relevance, relevance_text
from .ranking import NestedVisualTokenRanker, RankingConfig, RankingResult
from .vision_saliency import VisionAttentionSaliencyCollector, vision_model_from_qwen

__all__ = [
    "NestedVisualTokenRanker",
    "PromptRelevanceScores",
    "RankingConfig",
    "RankingResult",
    "VisionAttentionSaliencyCollector",
    "compute_prompt_relevance",
    "relevance_text",
    "vision_model_from_qwen",
]
