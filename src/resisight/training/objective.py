"""The ResiSight objective.

For a student response ``y`` generated from the retained tokens ``V_K``:

* ``T_N`` / ``T_K`` are the EMA teacher distributions with the gold reference and the
  full (``V_N``) or retained (``V_K``) visual tokens, scored on the student prefixes.
* The teacher target ``Q*_B`` keeps a high-probability support that always contains
  the generated token and is renormalized on it; the student stays normalized over
  the full vocabulary. ``d_B,t = KL(Q*_B,t || p_student,t)``.
* CBCG: ``gamma_t = gamma_min + (1 - gamma_min) * sigmoid((eps_g - JS(T_N, T_K)) / tau_g)``
  scales only the full-view numerator.
* PHR weights ``w_B,t = eta + (1 - eta) * s / (s + c)`` with ``s = [S_B,t]_+``.
* ``D_N = sum_t w_N,t gamma_t d_N,t / max(sum_t w_N,t, 1)`` and
  ``D_K = sum_t w_K,t d_K,t / max(sum_t w_K,t, 1)``.
* ``L = D_N + 1[r < 1] lambda_K D_K + lambda_A L_A`` where ``L_A`` is the gold
  answer/end cross-entropy.

All probability arithmetic runs in float32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


def _float_log_softmax(logits: Any) -> Any:
    return F.log_softmax(logits.float(), dim=-1)


def js_divergence_from_logits(first_logits: Any, second_logits: Any) -> Any:
    """Jensen-Shannon divergence over the raw full-vocabulary distributions (nats)."""

    if first_logits.shape != second_logits.shape:
        raise ValueError("JS divergence requires equal logit shapes")
    first_log_prob = _float_log_softmax(first_logits)
    second_log_prob = _float_log_softmax(second_logits)
    mixture_log_prob = torch.logaddexp(first_log_prob, second_log_prob) - math.log(2.0)
    first_prob = first_log_prob.exp()
    second_prob = second_log_prob.exp()
    first_difference = torch.where(
        first_prob > 0, first_log_prob - mixture_log_prob, torch.zeros_like(first_log_prob)
    )
    second_difference = torch.where(
        second_prob > 0, second_log_prob - mixture_log_prob, torch.zeros_like(second_log_prob)
    )
    first_kl = (first_prob * first_difference).sum(dim=-1)
    second_kl = (second_prob * second_difference).sum(dim=-1)
    return (0.5 * (first_kl + second_kl)).clamp(0.0, math.log(2.0))


@dataclass(frozen=True)
class SparseTeacherDistribution:
    """A teacher distribution represented on a fixed-width sparse support."""

    indices: Any
    probabilities: Any
    valid: Any


def teacher_target(
    teacher_logits: Any,
    generated_ids: Any,
    *,
    top_k: int,
    relative_beta: float,
    temperature: float = 1.0,
) -> SparseTeacherDistribution:
    """Build the detached target ``Q*``: support selection, then renormalization.

    The support is the top-``k`` teacher tokens that are also plausible
    (``T(v) >= beta * max T``). The generated token is always included (replacing
    the least likely top-``k`` slot when absent), so every visited state receives a
    target. A manual softmax with a numerical floor keeps every support item
    strictly positive in fp32.
    """

    if not 0.0 <= relative_beta <= 1.0 or top_k <= 0 or temperature <= 0:
        raise ValueError("Invalid teacher-support settings")
    vocabulary_size = int(teacher_logits.shape[-1])
    if teacher_logits.shape[:-1] != generated_ids.shape:
        raise ValueError("generated_ids must match the non-vocabulary logit dimensions")
    support_size = min(int(top_k), vocabulary_size)
    with torch.no_grad():
        log_prob = _float_log_softmax(teacher_logits.detach().float() / float(temperature))
        if support_size == vocabulary_size:
            shape = (*teacher_logits.shape[:-1], vocabulary_size)
            indices = torch.arange(vocabulary_size, device=teacher_logits.device)
            indices = indices.view(*([1] * generated_ids.ndim), vocabulary_size).expand(shape)
            candidate_log_prob = log_prob
        else:
            candidate_log_prob, indices = log_prob.topk(support_size, dim=-1)
        if relative_beta == 0:
            valid = torch.ones_like(indices, dtype=torch.bool)
        else:
            floor = log_prob.amax(dim=-1, keepdim=True) + math.log(relative_beta)
            valid = candidate_log_prob >= floor

        target_is_valid = (generated_ids >= 0) & (generated_ids < vocabulary_size)
        safe_generated = generated_ids.clamp(0, vocabulary_size - 1).long()
        generated_matches = indices == safe_generated.unsqueeze(-1)
        generated_present = generated_matches.any(dim=-1)
        valid |= generated_matches & target_is_valid.unsqueeze(-1)
        replace_generated = target_is_valid & ~generated_present
        slot = support_size - 1
        indices = indices.clone()
        indices[..., slot] = torch.where(replace_generated, safe_generated, indices[..., slot])
        valid = valid.clone()
        valid[..., slot] |= replace_generated

        candidate_log_prob = log_prob.gather(-1, indices)
        masked = candidate_log_prob.masked_fill(~valid, -torch.inf)
        shifted = (masked - masked.amax(dim=-1, keepdim=True)).clamp_min(-80.0)
        unnormalized = torch.where(valid, shifted.exp(), torch.zeros_like(shifted))
        probabilities = unnormalized / unnormalized.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(torch.float32).tiny
        )
    return SparseTeacherDistribution(indices=indices, probabilities=probabilities, valid=valid)


def sparse_kl_to_logits(target: SparseTeacherDistribution, prediction_logits: Any, *,
                        temperature: float = 1.0) -> Any:
    """``KL(sparse target || full-vocabulary student)`` per position, in fp32."""

    prediction_log_prob = _float_log_softmax(prediction_logits.float() / float(temperature))
    gathered = prediction_log_prob.float().gather(-1, target.indices.long())
    probability = target.probabilities.float()
    target_log_prob = probability.clamp_min(torch.finfo(torch.float32).tiny).log()
    terms = torch.where(target.valid, probability * (target_log_prob - gathered), torch.zeros_like(probability))
    return terms.sum(dim=-1).clamp_min(0.0)


def cbcg_gate(js: Any, *, epsilon: float, tau: float, gamma_min: float) -> Any:
    """Cross-Budget Compatibility Gate: a bounded, decreasing sigmoid of view disagreement."""

    if not 0 < gamma_min < 1 or tau <= 0:
        raise ValueError("CBCG requires 0 < gamma_min < 1 and tau > 0")
    return gamma_min + (1.0 - gamma_min) * torch.sigmoid((float(epsilon) - js.float()) / float(tau))


def phr_weights(positive_rescue: Any, mask: Any, *, saturation: float, floor: float) -> Any:
    """PHR weights ``eta + (1 - eta) * s / (s + c)`` on valid positions (0 elsewhere)."""

    values = positive_rescue.detach().float().clamp(0.0, 1.0)
    # Keep zero rescue exactly zero.
    saturated = torch.where(values == 0, values, values / (values + float(saturation)))
    saturated = saturated * mask.float()
    return (float(floor) + (1.0 - float(floor)) * saturated) * mask.to(torch.float32)


def per_example_masked_mean(values: Any, mask: Any) -> Any:
    """Average valid positions within each example, then average examples."""

    valid = mask.bool()
    effective = valid.to(values.dtype)
    denominator = effective.sum(dim=-1)
    weighted = torch.where(effective != 0, values * effective, torch.zeros_like(values))
    per_example = weighted.sum(dim=-1) / denominator.clamp_min(1.0)
    valid_examples = denominator > 0
    return (per_example * valid_examples.to(per_example.dtype)).sum() / valid_examples.sum().clamp_min(1)


def normalized_branch_loss(per_token_loss: Any, *, mask: Any, weights: Any, attenuation: Any) -> Any:
    """``sum_t w_t a_t d_t / max(sum_t w_t, 1)`` per example, then the mean over examples.

    The attenuation (CBCG gate) enters only the numerator.
    """

    valid = mask.bool()
    denominator = torch.where(valid, weights.to(per_token_loss.dtype), torch.zeros_like(per_token_loss)).sum(dim=-1)
    coefficient = torch.where(
        valid,
        weights.to(per_token_loss.dtype) * attenuation.to(per_token_loss.dtype),
        torch.zeros_like(per_token_loss),
    )
    weighted = torch.where(coefficient != 0, coefficient * per_token_loss, torch.zeros_like(per_token_loss))
    per_example = weighted.sum(dim=-1) / denominator.clamp_min(1.0)
    valid_examples = denominator > 0
    return (per_example * valid_examples.to(per_example.dtype)).sum() / valid_examples.sum().clamp_min(1)


def answer_cross_entropy(logits: Any, target_ids: Any, target_mask: Any) -> Any:
    """Mean CE over target tokens within each example, then the mean over examples."""

    mask = target_mask.bool()
    counts = mask.sum(dim=-1)
    if bool((counts <= 0).any()):
        raise ValueError("Every answer/end example requires at least one target")
    vocabulary = int(logits.shape[-1])
    safe = torch.where(mask, target_ids, torch.zeros_like(target_ids)).long()
    per_token = F.cross_entropy(logits.float().reshape(-1, vocabulary), safe.reshape(-1),
                                reduction="none").reshape(target_ids.shape)
    return ((per_token * mask).sum(dim=-1) / counts).mean()


@dataclass(frozen=True)
class ObjectiveSettings:
    lambda_retained: float
    lambda_answer: float
    support_top_k: int
    support_relative_beta: float
    teacher_temperature: float
    gate_epsilon: float
    gate_tau: float
    gate_gamma_min: float
    phr_saturation: float
    phr_weight_floor: float

    @classmethod
    def from_config(cls, objective: dict[str, Any]) -> ObjectiveSettings:
        support, gate, phr = objective["teacher_support"], objective["cbcg"], objective["phr"]
        return cls(
            lambda_retained=float(objective["lambda_retained"]),
            lambda_answer=float(objective["lambda_answer"]),
            support_top_k=int(support["top_k"]),
            support_relative_beta=float(support["relative_beta"]),
            teacher_temperature=float(support.get("temperature", 1.0)),
            gate_epsilon=float(gate["epsilon"]),
            gate_tau=float(gate["tau"]),
            gate_gamma_min=float(gate["gamma_min"]),
            phr_saturation=float(phr["saturation"]),
            phr_weight_floor=float(phr["weight_floor"]),
        )


@dataclass(frozen=True)
class ObjectiveOutput:
    total: Any
    full_view: Any  # D_N (gated)
    retained_view: Any  # D_K (zero at full retention)
    answer_ce: Any  # L_A
    full_view_kl: Any  # unweighted per-example mean of d_N
    retained_view_kl: Any
    teacher_js: Any
    gate: Any
    full_rescue: Any
    retained_rescue: Any


def resisight_objective(
    *,
    student_logits: Any,
    full_teacher_logits: Any,
    retained_teacher_logits: Any | None,
    generated_ids: Any,
    mask: Any,
    full_rescue: Any,
    retained_rescue: Any | None,
    answer_ce: Any,
    settings: ObjectiveSettings,
) -> ObjectiveOutput:
    """Combine both teacher branches, CBCG, PHR and the answer/end CE.

    ``retained_teacher_logits=None`` marks requested full retention: the retained
    branch is omitted and the gate is computed at ``J_t = 0``.
    """

    if student_logits.ndim != 3 or full_teacher_logits.shape != student_logits.shape:
        raise ValueError("Teacher and student logits must align as [batch, tokens, vocabulary]")
    if generated_ids.shape != student_logits.shape[:-1] or mask.shape != generated_ids.shape:
        raise ValueError("generated_ids and mask must align with the logits")
    mask = mask.bool()
    full_teacher = full_teacher_logits.detach()
    is_full = retained_teacher_logits is None
    retained_teacher = full_teacher if is_full else retained_teacher_logits.detach()
    js = js_divergence_from_logits(full_teacher, retained_teacher).detach()
    gate = cbcg_gate(js, epsilon=settings.gate_epsilon, tau=settings.gate_tau,
                     gamma_min=settings.gate_gamma_min)
    support = dict(top_k=settings.support_top_k, relative_beta=settings.support_relative_beta,
                   temperature=settings.teacher_temperature)
    scale = settings.teacher_temperature ** 2

    full_target = teacher_target(full_teacher, generated_ids, **support)
    full_kl = sparse_kl_to_logits(full_target, student_logits, temperature=settings.teacher_temperature) * scale
    full_weights = phr_weights(full_rescue, mask, saturation=settings.phr_saturation,
                               floor=settings.phr_weight_floor)
    full_view = normalized_branch_loss(full_kl, mask=mask, weights=full_weights, attenuation=gate)
    zero = student_logits.float().sum() * 0.0

    if is_full:
        retained_view = zero
        retained_kl_mean = zero.detach()
        total = full_view
        retained_rescue_mean = zero.detach()
    else:
        if retained_teacher_logits.shape != student_logits.shape or retained_rescue is None:
            raise ValueError("Compressed budgets require retained-view logits and rescue scores")
        retained_target = teacher_target(retained_teacher, generated_ids, **support)
        retained_kl = sparse_kl_to_logits(
            retained_target, student_logits, temperature=settings.teacher_temperature
        ) * scale
        retained_weights = phr_weights(retained_rescue, mask, saturation=settings.phr_saturation,
                                       floor=settings.phr_weight_floor)
        retained_view = normalized_branch_loss(retained_kl, mask=mask, weights=retained_weights,
                                               attenuation=torch.ones_like(retained_weights))
        retained_kl_mean = per_example_masked_mean(retained_kl.detach(), mask)
        total = full_view + settings.lambda_retained * retained_view
        retained_rescue_mean = per_example_masked_mean(retained_rescue.float() * mask.float(), mask)
    total = total + settings.lambda_answer * answer_ce
    return ObjectiveOutput(
        total=total,
        full_view=full_view,
        retained_view=retained_view,
        answer_ce=answer_ce,
        full_view_kl=per_example_masked_mean(full_kl.detach(), mask),
        retained_view_kl=retained_kl_mean,
        teacher_js=per_example_masked_mean(js, mask),
        gate=per_example_masked_mean(gate, mask),
        full_rescue=per_example_masked_mean(full_rescue.float() * mask.float(), mask),
        retained_rescue=retained_rescue_mean,
    )


__all__ = [
    "ObjectiveOutput",
    "ObjectiveSettings",
    "SparseTeacherDistribution",
    "answer_cross_entropy",
    "cbcg_gate",
    "js_divergence_from_logits",
    "normalized_branch_loss",
    "per_example_masked_mean",
    "phr_weights",
    "resisight_objective",
    "sparse_kl_to_logits",
    "teacher_target",
]
