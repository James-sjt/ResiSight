"""ResiSight: on-policy self-distillation of a decoder for compressed visual tokens.

Subpackages:

* ``resisight.model``: Qwen3.5 loading, decoder LoRA and the compressed-sequence
  wrapper that rebuilds a shortened multimodal sequence from cached features.
* ``resisight.compression``: the training-free visual-token ranker (VisPruner-based
  saliency with prompt relevance) that produces one nested ordering per example.
* ``resisight.data``: M3CoT preparation, training prompts and the feature cache.
* ``resisight.training``: the ResiSight objective (full/retained EMA teachers, CBCG,
  PHR, answer/end CE) and the distributed training loop.
"""

__version__ = "0.1.0"
