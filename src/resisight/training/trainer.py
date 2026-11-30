"""ResiSight training loop (torchrun + DDP, LoRA-only updates).

One microbatch of ``compute_loss``:

1. **Rollout.** The current student generates a response from the retained visual
   tokens ``V_K`` (no gradients, dropout off).
2. **EMA teachers.** With the EMA adapter installed, the gold-reference teacher
   prompt scores the student prefixes with the full visual tokens (``T_N``) and,
   below full retention, with the student's exact retained tokens (``T_K``).
3. **PHR.** Still under the EMA adapter, answer-free intact/degraded passes with
   paired prefix masks give the rescue scores for each view.
4. **Student.** A separate teacher-forced student forward on the response supplies
   gradients. It always goes through the DDP wrapper, so gradients are averaged
   across ranks at every budget.
5. **Answer/end CE.** The gold answer text and assistant-end token are supervised
   after the student's own reasoning and the ``Final answer:`` delimiter.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from ..config import save_resolved_config, validate_training_config
from ..data.cache import (
    CacheCompatibilityError,
    CacheRecord,
    DegradedFeatureStoreReader,
    ShardedTensorCacheReader,
    record_to_device,
)
from ..data.cache_builder import compatibility_settings
from ..data.prompts import (
    ASSISTANT_END_TOKEN,
    DELIMITER_TEXTS,
    FINAL_ANSWER_DELIMITER,
    gold_answer_text,
    student_prompt,
    teacher_prompt,
)
from ..data.teacher_layout import teacher_record
from ..distributed import DistributedContext, initialize_distributed, seed_everything
from ..model.identity import check_native_identity
from ..model.loading import (
    attach_decoder_lora,
    freeze_all_parameters,
    load_model,
    load_processor,
    save_adapter,
    trainable_parameter_summary,
    unwrap_model,
)
from ..model.sequence import QwenCompressedModel, append_response_tokens, collate_shortened
from ..utils import atomic_json_dump, read_jsonl, stable_hash
from .budgets import budget_schedule_from_config
from .data_loader import training_loader
from .ema import AdapterEMA
from .objective import ObjectiveOutput, ObjectiveSettings, answer_cross_entropy, resisight_objective
from .phr import PHRSettings, paired_hellinger_rescue
from .rollout import greedy_response
from .tracking import init_wandb


def _token_ids(tokenizer: Any, text: str) -> tuple[int, ...]:
    return tuple(int(value) for value in tokenizer.encode(text, add_special_tokens=False))


@contextmanager
def dropout_disabled(model: Any) -> Iterator[None]:
    previous = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(previous)


@dataclass
class TrainerState:
    global_step: int = 0
    data_epoch: int = 0
    batches_in_epoch: int = 0


class ResiSightTrainer:
    """Optimizes the decoder LoRA with the ResiSight objective."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        model: Any,
        tokenizer: Any,
        degraded_features: Any,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        context: DistributedContext | None = None,
        output_dir: str | Path | None = None,
        resume_signature: Mapping[str, Any] | None = None,
        logger: Any | None = None,
    ) -> None:
        self.config = config
        self.context = context or DistributedContext()
        self.model = model  # DDP wrapper when distributed
        self.module = unwrap_model(model)
        budgets = config["budgets"]
        view_kwargs = dict(minimum_tokens=int(budgets["minimum_tokens"]),
                           rounding_multiple=int(budgets["rounding_multiple"]),
                           degraded_feature_resolver=degraded_features)
        # The student forward runs through ``model`` (DDP); every no-grad and auxiliary
        # pass uses the unwrapped module.
        self.student_view = QwenCompressedModel(model, **view_kwargs)
        self.view = QwenCompressedModel(self.module, **view_kwargs)
        self.fixed_budget = budgets["mode"] == "fixed"
        self.budgets = budget_schedule_from_config(config)
        self.tokenizer = tokenizer
        eos = tokenizer.convert_tokens_to_ids(ASSISTANT_END_TOKEN)
        if eos != tokenizer.eos_token_id:
            raise ValueError("The tokenizer end-of-sequence token must be the assistant-end token")
        self.eos_token_id = int(eos)
        self.delimiter_ids = _token_ids(tokenizer, FINAL_ANSWER_DELIMITER)
        self.delimiters = sorted({_token_ids(tokenizer, text) for text in DELIMITER_TEXTS} | {self.delimiter_ids},
                                 key=len, reverse=True)
        self.objective = ObjectiveSettings.from_config(config["objective"])
        self.phr = PHRSettings.from_config(config["objective"]["phr"])
        self.max_new_tokens = int(config["rollout"]["max_new_tokens"])
        self.max_teacher_prompt_tokens = int(config["preprocessing"].get("max_teacher_prompt_tokens", 4096))
        weight = self.module.get_input_embeddings().weight
        # PHR masks replace response-token embeddings with the mean input embedding.
        self.neutral_embedding = weight.detach().mean(dim=0, dtype=torch.float32).to(dtype=weight.dtype)
        self.device = weight.device
        self.ema = AdapterEMA(model, decay=float(config["ema"]["decay"]))

        training = config["training"]
        self.max_steps = int(training["max_steps"])
        self.accumulation = gradient_accumulation_steps(config, self.context.world_size)
        self.max_grad_norm = float(config["optimization"]["max_grad_norm"])
        self.log_every = int(training.get("log_every_steps", 1))
        self.save_every = int(training.get("save_every_steps", 0))
        self.seed = int(training["seed"])
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.output_dir = Path(output_dir or training["output_dir"])
        self.resume_signature = dict(resume_signature or {})
        self.logger = logger
        self.state = TrainerState()
        self._loader: Any = None
        self._iterator: Iterator[Any] | None = None
        self._loaded_rng: Mapping[str, Any] | None = None

    # ------------------------------------------------------------------ targets

    def answer_target_ids(self, source: Mapping[str, Any]) -> tuple[int, ...] | None:
        """``" <gold answer text>"`` tokens plus the assistant-end token, or None."""

        text = gold_answer_text(source)
        if text is None:
            return None
        answer_ids = _token_ids(self.tokenizer, f" {text}")
        if not answer_ids:
            raise ValueError("The gold answer text tokenized to an empty sequence")
        if _token_ids(self.tokenizer, f"{FINAL_ANSWER_DELIMITER} {text}") != self.delimiter_ids + answer_ids:
            raise ValueError("The gold answer does not tokenize cleanly after the Final answer delimiter")
        return answer_ids + (self.eos_token_id,)

    def answer_prefix_ids(self, generated: Sequence[int]) -> tuple[int, ...]:
        """Student tokens up to the first ``Final answer:`` delimiter (inclusive).

        Tokens after the assistant-end token are ignored. Without a delimiter the full
        reasoning is kept and the delimiter is appended (for the CE input only).
        """

        values = tuple(int(value) for value in generated)
        end = next((index for index, value in enumerate(values) if value == self.eos_token_id), len(values))
        values = values[:end]
        for index in range(len(values)):
            for delimiter in self.delimiters:
                if values[index:index + len(delimiter)] == delimiter:
                    return values[:index + len(delimiter)]
        return values + self.delimiter_ids

    # ---------------------------------------------------------------- one batch

    def _prepare(self, records: Sequence[CacheRecord]) -> tuple[list[CacheRecord], list[CacheRecord]]:
        students, teachers = [], []
        for record in records:
            source = record.metadata["source_metadata"]
            prompt = student_prompt(source)
            if record.metadata.get("prompt") != prompt:
                raise ValueError(f"Cached prompt of {record.sample_id!r} is not the student prompt")
            if self.fixed_budget:
                grid = torch.as_tensor(record.image_grid_thw).reshape(-1, 3)
                if int(grid.shape[0]) != 1 or int(grid[0, 0]) != 1:
                    raise ValueError("Fixed-budget training requires exactly one still image per example")
            teacher_text = teacher_prompt(source, self.tokenizer, max_prompt_tokens=self.max_teacher_prompt_tokens)
            teachers.append(record_to_device(teacher_record(
                record, tokenizer=self.tokenizer, student_prompt_text=prompt, teacher_prompt_text=teacher_text,
            ), self.device))
            students.append(record_to_device(record, self.device))
        return students, teachers

    def _rescue(self, records: Sequence[CacheRecord], generated: Any, mask: Any,
                selected: Sequence[Any] | None, retention_ratio: float) -> Any:
        """Positive PHR scores ``[S]_+`` for one view (``selected=None``: full view)."""

        rows = []
        for index, record in enumerate(records):
            length = int(mask[index].sum().item())
            evidence = ({"selected_indices": selected[index]} if selected is not None
                        else {"retention_ratio": 1.0})
            signed = paired_hellinger_rescue(
                self.module,
                self.view.embedding,
                self.view.build(record, degraded=False, **evidence),
                self.view.build(record, degraded=True, **evidence),
                generated[index, :length],
                self.neutral_embedding,
                sample_id=record.sample_id,
                requested_ratio=float(retention_ratio),
                settings=self.phr,
            )
            row = signed.new_zeros((int(generated.shape[1]),))
            row[:length] = signed
            rows.append(row)
        return torch.stack(rows, dim=0).clamp(0.0, 1.0)

    def _answer_end_ce(self, records: Sequence[CacheRecord], selected: Sequence[Any],
                       generated: Any, mask: Any) -> tuple[Any, float]:
        conditioned, target_lengths = [], []
        for row, record in enumerate(records):
            target = self.answer_target_ids(record.metadata["source_metadata"])
            if target is None:
                continue  # missing gold choice text: no CE, distillation unchanged
            prompt = self.view.build(record, selected_indices=selected[row])
            prefix = self.answer_prefix_ids(generated[row][mask[row].bool()].detach().cpu().tolist())
            prefix_ids = prompt.input_ids.new_tensor(prefix)
            target_ids = prompt.input_ids.new_tensor(target)
            sequence = append_response_tokens(prompt, torch.cat((prefix_ids, target_ids)),
                                              embedding=self.view.embedding)
            labels = sequence.input_ids.new_full((sequence.sequence_length,), -100)
            start = prompt.sequence_length + len(prefix)
            labels[start:start + len(target)] = target_ids
            conditioned.append(replace(sequence, labels=labels))
            target_lengths.append(len(target))
        coverage = len(conditioned) / max(len(records), 1)
        if not conditioned:
            anchor = next(value for value in self.module.parameters() if value.requires_grad)
            return anchor.reshape(-1)[0].float() * 0.0, coverage
        padded = collate_shortened(conditioned)
        kwargs = padded.as_model_kwargs(include_labels=False, use_cache=False)
        if len(conditioned) == 1:
            kwargs["logits_to_keep"] = target_lengths[0] + 1
        logits = self.module(**kwargs).logits
        aligned = logits[:, :-1].contiguous()
        if len(conditioned) == 1 and int(logits.shape[1]) == target_lengths[0] + 1:
            targets = padded.labels[:, -target_lengths[0]:].contiguous()
        else:
            targets = padded.labels[:, 1:].contiguous()
        # Examples without a target keep the full-batch denominator.
        return answer_cross_entropy(aligned, targets, targets != -100) * coverage, coverage

    def compute_loss(self, records: Sequence[CacheRecord], retention_ratio: float) -> tuple[ObjectiveOutput, dict[str, Any]]:
        students, teachers = self._prepare(records)
        is_full = float(retention_ratio) == 1.0
        with dropout_disabled(self.model), torch.no_grad():
            prompts = [self.view.build(record, retention_ratio=float(retention_ratio)) for record in students]
            selected = [prompt.selected_visual_indices.detach().clone() for prompt in prompts]
            responses = [greedy_response(self.module, prompt, max_new_tokens=self.max_new_tokens,
                                         eos_token_ids=(self.eos_token_id,)) for prompt in prompts]
            width = max(int(response.numel()) for response in responses)
            generated = responses[0].new_full((len(responses), width), self.eos_token_id)
            mask = torch.zeros((len(responses), width), dtype=torch.bool, device=responses[0].device)
            for index, response in enumerate(responses):
                generated[index, :response.numel()] = response
                mask[index, :response.numel()] = True
            retained = None if is_full else selected
            with self.ema.average_parameters(self.model):
                full_teacher = self.view.response_logits(teachers, generated, mask)
                retained_teacher = (None if is_full else
                                    self.view.response_logits(teachers, generated, mask, selected_indices=selected))
                full_rescue = self._rescue(students, generated, mask, None, retention_ratio)
                retained_rescue = (None if is_full else
                                   self._rescue(students, generated, mask, selected, retention_ratio))
        student_logits = self.student_view.response_logits(students, generated, mask, selected_indices=retained)
        answer_ce, coverage = self._answer_end_ce(students, selected, generated, mask)
        output = resisight_objective(
            student_logits=student_logits,
            full_teacher_logits=full_teacher,
            retained_teacher_logits=retained_teacher,
            generated_ids=generated,
            mask=mask,
            full_rescue=full_rescue,
            retained_rescue=retained_rescue,
            answer_ce=answer_ce,
            settings=self.objective,
        )
        retained_counts = [int(value.numel()) for value in selected]
        visual_counts = [record.num_visual_tokens for record in students]
        telemetry = {
            "rollout/response_tokens": float(mask.sum(dim=-1).float().mean().item()),
            "rollout/response_cap_rate": sum(
                int(response.numel()) >= self.max_new_tokens and int(response[-1]) != self.eos_token_id
                for response in responses) / len(responses),
            "rollout/retained_visual_tokens": sum(retained_counts) / len(retained_counts),
            "rollout/visual_tokens": sum(visual_counts) / len(visual_counts),
            "rollout/realized_retention": sum(retained_counts) / max(sum(visual_counts), 1),
            "rollout/answer_supervision_coverage": coverage,
        }
        return output, telemetry

    # ------------------------------------------------------------- optimization

    def _output_metrics(self, output: ObjectiveOutput) -> dict[str, Any]:
        return {
            "objective/total": output.total.detach().float(),
            "objective/full_view": output.full_view.detach().float(),
            "objective/retained_view": (self.objective.lambda_retained * output.retained_view).detach().float(),
            "objective/answer_end_ce": (self.objective.lambda_answer * output.answer_ce).detach().float(),
            "loss/full_view_kl": output.full_view_kl.float(),
            "loss/retained_view_kl": output.retained_view_kl.float(),
            "loss/answer_end_ce": output.answer_ce.detach().float(),
            "cbcg/teacher_js": output.teacher_js.float(),
            "cbcg/gate": output.gate.float(),
            "phr/full_view_rescue": output.full_rescue.float(),
            "phr/retained_view_rescue": output.retained_rescue.float(),
        }

    def _reduce(self, sums: Mapping[str, Any], divisor: int) -> dict[str, float]:
        keys = sorted(sums)
        packed = torch.stack([torch.as_tensor(sums[key], device=self.device, dtype=torch.float32) / divisor
                              for key in keys])
        if self.context.enabled:
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
            packed /= self.context.world_size
        return {key: float(value.item()) for key, value in zip(keys, packed, strict=True)}

    def _all_true(self, value: bool) -> bool:
        flag = torch.tensor(int(bool(value)), dtype=torch.int32, device=self.device)
        if self.context.enabled:
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return bool(flag.item())

    def _next_batch(self) -> Any:
        assert self._iterator is not None and self._loader is not None
        try:
            batch = next(self._iterator)
        except StopIteration:
            self.state.data_epoch += 1
            self.state.batches_in_epoch = 0
            self._loader.batch_sampler.set_epoch(self.state.data_epoch)
            self._iterator = iter(self._loader)
            batch = next(self._iterator)
        self.state.batches_in_epoch += 1
        return batch

    def _write_log(self, metrics: Mapping[str, float]) -> None:
        if not self.context.is_main:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": self.state.global_step, **metrics}, sort_keys=True) + "\n")
        if self.logger is not None:
            self.logger.log(self.state.global_step, metrics)

    def train(self, loader: Any, *, resume_from: str | Path | None = None) -> TrainerState:
        if self.optimizer is None or self.scheduler is None:
            raise ValueError("Training requires an optimizer and a scheduler")
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        if self.state.global_step == 0:
            process_key = self.seed + self.context.rank
            random.seed(process_key)
            torch.manual_seed(process_key)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(process_key)
        self._loader = loader
        loader.batch_sampler.set_epoch(self.state.data_epoch)
        self._iterator = iter(loader)
        for _ in range(self.state.batches_in_epoch if resume_from is not None else 0):
            next(self._iterator)
        if self._loaded_rng is not None:
            self._restore_rng(self._loaded_rng)
        self.model.train()
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        progress = tqdm(total=self.max_steps, initial=self.state.global_step, desc="ResiSight", unit="step",
                        dynamic_ncols=True, disable=not self.context.is_main)
        last_saved = self.state.global_step if resume_from is not None else -1
        try:
            while self.state.global_step < self.max_steps:
                started = time.perf_counter()
                ratio = self.budgets.ratio(self.state.global_step)
                self.optimizer.zero_grad(set_to_none=True)
                sums: dict[str, Any] = {}
                finite = True
                for micro in range(self.accumulation):
                    batch = self._next_batch()
                    synchronize = micro + 1 == self.accumulation
                    no_sync = getattr(self.model, "no_sync", None)
                    with (no_sync() if not synchronize and callable(no_sync) else nullcontext()):
                        output, telemetry = self.compute_loss(batch, ratio)
                        (output.total / self.accumulation).backward()
                    finite = finite and bool(torch.isfinite(output.total.detach()).all().item())
                    for key, value in {**self._output_metrics(output), **telemetry}.items():
                        sums[key] = sums.get(key, 0.0) + value
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm))
                grads_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                                   for parameter in parameters)
                if not self._all_true(finite and math.isfinite(grad_norm) and grads_finite):
                    # Skip the update (and the EMA update) without consuming the step.
                    self.optimizer.zero_grad(set_to_none=True)
                    self._write_log({"train/nonfinite_step_skipped": 1.0, "budget/retention_ratio": ratio})
                    continue
                self.optimizer.step()
                self.scheduler.step()
                self.ema.update(self.model)
                self.state.global_step += 1
                metrics = self._reduce(sums, self.accumulation)
                metrics.update({
                    "budget/retention_ratio": float(ratio),
                    f"objective/total/ratio_{float(ratio)!r}": metrics["objective/total"],
                    "train/grad_norm": grad_norm,
                    "train/learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                    "train/step_seconds": time.perf_counter() - started,
                    "train/nonfinite_step_skipped": 0.0,
                })
                progress.set_postfix({"loss": f"{metrics['objective/total']:.4f}", "retention": f"{ratio:.3f}"},
                                     refresh=False)
                progress.update(1)
                if self.log_every and self.state.global_step % self.log_every == 0:
                    self._write_log(metrics)
                if self.save_every and self.state.global_step % self.save_every == 0:
                    self.save_checkpoint()
                    last_saved = self.state.global_step
        finally:
            progress.close()
        if last_saved != self.state.global_step:
            self.save_checkpoint()
        return self.state

    # -------------------------------------------------------------- checkpoints

    def _rng_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"python": random.getstate(), "torch_cpu": torch.random.get_rng_state()}
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def _restore_rng(state: Mapping[str, Any]) -> None:
        random.setstate(state["python"])
        torch.random.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])

    def save_checkpoint(self) -> Path:
        """Save adapter, EMA, optimizer, scheduler and every rank's RNG state."""

        target = self.output_dir / f"checkpoint-{self.state.global_step:08d}"
        local = self._rng_state()
        if self.context.enabled:
            gathered: list[Any] | None = [None] * self.context.world_size if self.context.is_main else None
            torch.distributed.gather_object(local, gathered, dst=0)
        else:
            gathered = [local]
        if self.context.is_main:
            target.mkdir(parents=True, exist_ok=True)
            state = {
                "resume_signature": self.resume_signature,
                "trainer_state": asdict(self.state),
                "adapter": self.ema.current_state_dict(self.model),
                "ema": self.ema.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "rng_by_rank": gathered,
            }
            temporary = target / f"trainer_state.pt.tmp-{os.getpid()}"
            torch.save(state, temporary)
            temporary.replace(target / "trainer_state.pt")
            save_adapter(self.module, target / "adapter")
        self.context.barrier()
        return target

    def load_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        state = torch.load(path / "trainer_state.pt" if path.is_dir() else path, map_location="cpu",
                           weights_only=False)
        if state["resume_signature"] != self.resume_signature:
            raise ValueError("The checkpoint was produced by an incompatible configuration")
        if len(state["rng_by_rank"]) != self.context.world_size:
            raise ValueError("Resuming requires the same number of processes as the checkpoint")
        self.ema.load_current_state_dict(self.model, state["adapter"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.state = TrainerState(**state["trainer_state"])
        self._loaded_rng = state["rng_by_rank"][self.context.rank]
        self._restore_rng(self._loaded_rng)


# ------------------------------------------------------------------- set-up


def gradient_accumulation_steps(config: Mapping[str, Any], world_size: int) -> int:
    training = config["training"]
    per_step = int(training["micro_batch_size_per_gpu"]) * int(world_size)
    global_batch = int(training["effective_global_batch_size"])
    if global_batch % per_step:
        raise ValueError(f"effective_global_batch_size={global_batch} is not divisible by "
                         f"micro_batch_size_per_gpu x world_size = {per_step}")
    return global_batch // per_step


def build_optimizer(model: Any, config: Mapping[str, Any]) -> Any:
    settings = config["optimization"]
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    kwargs: dict[str, Any] = {
        "lr": float(settings["learning_rate"]),
        "weight_decay": float(settings["weight_decay"]),
        "betas": tuple(float(value) for value in settings["adam_betas"]),
        "eps": float(settings["adam_epsilon"]),
    }
    if torch.cuda.is_available():
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(parameters, **kwargs)
    except (RuntimeError, TypeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(parameters, **kwargs)


def build_scheduler(optimizer: Any, config: Mapping[str, Any]) -> Any:
    """Linear warmup then cosine decay over ``learning_rate_horizon_steps``."""

    training = config["training"]
    horizon = int(training.get("learning_rate_horizon_steps") or training["max_steps"])
    warmup = int(round(horizon * float(config["optimization"]["warmup_ratio"])))
    name = str(config["optimization"].get("scheduler", "cosine"))
    if name not in {"cosine", "linear", "constant"}:
        raise ValueError(f"Unsupported scheduler {name!r}")

    def multiplier(step: int) -> float:
        if warmup > 0 and step < warmup:
            return step / max(warmup, 1)
        progress = min(max((step - warmup) / max(horizon - warmup, 1), 0.0), 1.0)
        if name == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        if name == "linear":
            return 1.0 - progress
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _resume_signature(config: Mapping[str, Any], *, world_size: int, cache_fingerprint: str,
                      train_ids: Sequence[str]) -> dict[str, Any]:
    training = config["training"]
    return {
        "model": config["model"],
        "lora": config["lora"],
        "ema": config["ema"],
        "rollout": config["rollout"],
        "objective": config["objective"],
        "budgets": config["budgets"],
        "optimization": config["optimization"],
        "training": {key: training.get(key) for key in (
            "seed", "max_steps", "learning_rate_horizon_steps", "effective_global_batch_size",
            "micro_batch_size_per_gpu")},
        "world_size": int(world_size),
        "cache_fingerprint": cache_fingerprint,
        "train_ids_sha256": stable_hash(list(train_ids)),
    }


def train_from_config(config: dict[str, Any], *, resume_from: str | Path | None = None) -> dict[str, Any]:
    """Load the cache and model, then run distributed ResiSight training."""

    from torch.nn.parallel import DistributedDataParallel

    validate_training_config(config)
    training = config["training"]
    distributed = training.get("distributed", {})
    context = initialize_distributed(backend=str(distributed.get("backend", "nccl")),
                                     tf32=bool(distributed.get("tf32", True)))
    logger = None
    succeeded = False
    reader = degraded = None
    try:
        accumulation = gradient_accumulation_steps(config, context.world_size)
        seed_everything(int(training["seed"]), context.rank)
        output_dir = Path(training["output_dir"])
        cache = config["data"]["cache"]
        reader = ShardedTensorCacheReader(cache["root"], verify_checksums=bool(cache.get("verify_checksums", True)),
                                          max_loaded_shards=int(cache.get("prefetch_shards", 2)))
        if reader.manifest.fingerprint_components.get("settings") != compatibility_settings(config):
            raise CacheCompatibilityError("The cache was built with different model/preprocessing/compression settings")
        degraded = DegradedFeatureStoreReader(Path(cache["root"]) / "degraded", expected_fingerprint=reader.fingerprint,
                                              verify_checksums=bool(cache.get("verify_checksums", True)),
                                              device=context.device)
        manifest_ids = {str(row["id"]) for row in read_jsonl(config["data"]["train_manifest"])}
        missing = manifest_ids.difference(reader.sample_ids)
        if missing:
            raise CacheCompatibilityError(f"{len(missing)} training IDs are missing from the cache")
        train_ids = [identifier for identifier in reader.sample_ids if identifier in manifest_ids]
        if context.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            save_resolved_config(config, output_dir / "resolved_config.yaml")
            logger = init_wandb(config, output_dir=output_dir, resumed=resume_from is not None)

        processor = load_processor(config)
        model = load_model(config, for_training=True)
        freeze_all_parameters(model)
        model = attach_decoder_lora(model, config["lora"])
        model.to(context.device)
        parameters = trainable_parameter_summary(model)
        if context.enabled:
            model = DistributedDataParallel(
                model, device_ids=[context.local_rank], output_device=context.local_rank,
                find_unused_parameters=False, broadcast_buffers=False, gradient_as_bucket_view=True,
            )
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)
        trainer = ResiSightTrainer(
            config=config, model=model, tokenizer=processor.tokenizer, degraded_features=degraded,
            optimizer=optimizer, scheduler=scheduler, context=context, output_dir=output_dir,
            resume_signature=_resume_signature(config, world_size=context.world_size,
                                               cache_fingerprint=reader.fingerprint, train_ids=train_ids),
            logger=logger,
        )
        if training.get("check_native_identity", True):
            tolerance = training.get("identity_tolerance", {"rtol": 0.02, "atol": 0.02})
            identifier = next(identifier for identifier in train_ids
                              if reader[identifier].metadata["source_metadata"].get("image_available", True))
            record = record_to_device(reader[identifier], context.device)
            with dropout_disabled(trainer.module), torch.random.fork_rng(devices=[trainer.device]):
                result = check_native_identity(trainer.module, processor, trainer.view, record,
                                               enable_thinking=bool(config["model"].get("enable_thinking", False)),
                                               rtol=float(tolerance["rtol"]), atol=float(tolerance["atol"]))
            atomic_json_dump(result, output_dir / f"native_identity_rank_{context.rank}.json")
            context.barrier()
        reader.close()  # drop decoded shards before DataLoader workers start
        loader = training_loader(reader, train_ids, config=config, rank=context.rank, world_size=context.world_size)
        state = trainer.train(loader, resume_from=resume_from)

        context.barrier()
        if context.is_main:
            final_dir = output_dir / "final_adapter"
            save_adapter(trainer.module, final_dir)
            atomic_json_dump({
                "global_step": state.global_step,
                "world_size": context.world_size,
                "gradient_accumulation_steps": accumulation,
                "effective_global_batch_size": int(training["effective_global_batch_size"]),
                "cache_fingerprint": reader.fingerprint,
                "trainable_parameters": parameters["trainable"],
            }, final_dir / "training_summary.json")
        context.barrier()
        succeeded = True
        return {"global_step": state.global_step, "output_dir": str(output_dir.resolve())}
    finally:
        if logger is not None:
            logger.finish(exit_code=0 if succeeded else 1)
        if degraded is not None:
            degraded.close()
        if reader is not None:
            reader.close()
        context.close()


__all__ = [
    "ResiSightTrainer",
    "TrainerState",
    "build_optimizer",
    "build_scheduler",
    "gradient_accumulation_steps",
    "train_from_config",
]
