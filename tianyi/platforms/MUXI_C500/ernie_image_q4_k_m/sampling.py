"""Sample the prompt enhancer's top-k logits with A100 Philox offsets."""

from typing import NamedTuple

import numpy as np
import torch
from comfy.text_encoders.llama import apply_penalty

from tianyi.platforms.MUXI_C500._philox import philox_words


class Draw(NamedTuple):
    token: int
    rank: int
    leaders: list
    scores: list
    weak_pairs: set


def spacing(value):
    value = value.bfloat16()
    return (
        torch.nextafter(value, torch.full_like(value, torch.inf)).float()
        - value.float()
    )


def breaks_tie(group, scores, prior):
    order = scores.argsort(descending=True, stable=True)
    return (
        prior.leaders[:2] == group[order].tolist() and prior.scores[0] > prior.scores[1]
    )


def resolve_ties(
    ids,
    scores,
    adjusted,
    mask,
    hidden,
    weight,
    prior,
    repetition_penalty,
    presence_penalty,
):
    weak = set()
    for score, count in zip(*torch.unique_consecutive(scores, return_counts=True)):
        if count == 1:
            continue
        tie = (scores == score).nonzero().flatten()
        group = ids[tie]
        if not (mask[group] == mask[group[0]]).all():
            continue
        raw = adjusted[group]
        first = int(tie[0])
        if not (raw == raw[0]).all():
            # Temperature rounding can merge distinct BF16 logits. Both passes
            # must agree before changing the order of the leading pair.
            if (
                first == 0
                and count == 2
                and prior is not None
                and breaks_tie(group, raw, prior)
            ):
                ids[tie] = group[raw.argsort(descending=True, stable=True)]
            continue
        fine = weight[group].float() @ hidden.flatten().float()
        if mask[group[0]]:
            fine = apply_penalty(fine, repetition_penalty, presence_penalty)
        if count == 2 and (fine[0] - fine[1]).abs() <= spacing(raw[0]) / 2:
            if first == 0:
                continue
            weak.add(first)
        if first != 0 or count == 2:
            ids[tie] = group[fine.argsort(descending=True, stable=True)]
    return weak


def recheck(scores, repeated, uniforms, noise, filtered, probs, top_p, min_p):
    # Recompute the full prefix only where BF16 rounding can change the draw.
    delta = scores[0] - scores[1]
    if delta == 0 and repeated[0] != repeated[1]:
        return "prefix"
    if delta <= 0.5 and (
        uniforms[1] > uniforms[0] or (delta == 0 and repeated[0] and repeated[1])
    ):
        return "prefix"
    if (
        probs[1] == 0
        and not repeated[0]
        and repeated[1]
        and filtered[2] != torch.finfo(scores.dtype).min
        and noise[0] > noise[1] * delta.exp()
    ):
        trial = scores.clone()
        for i, target in ((0, -torch.inf), (2, torch.inf)):
            value = trial[i].bfloat16()
            trial[i] = torch.nextafter(value, torch.full_like(value, target))
        p = trial.softmax(-1)
        trial[p < p.max() * min_p] = torch.finfo(trial.dtype).min
        if trial.softmax(-1)[:2].sum() <= top_p:
            return "prefix"
    n = int((probs > 0).sum())
    if (
        1 < n < len(scores) - 1
        and filtered[n] != torch.finfo(scores.dtype).min
        and repeated[:n].all()
        and not repeated[n]
    ):
        lower = filtered.clone()
        margin = spacing(filtered[n])
        lower[: n + 1] -= margin
        lower[n + 1 :] += margin
        if lower.softmax(-1)[: n + 1].sum() <= top_p:
            return "penalty"


def draw(
    logits,
    mask,
    step,
    *,
    seed,
    repetition_penalty,
    presence_penalty,
    temperature,
    top_k,
    top_p,
    min_p,
    projection=None,
    prior=None,
):
    raw = logits.flatten()
    adjusted = torch.where(
        mask,
        apply_penalty(raw.float(), repetition_penalty, presence_penalty).bfloat16(),
        raw,
    )
    weak = set()
    if projection is not None and prior is None:
        hidden, weight = projection
        top = adjusted.topk(top_k).indices
        group = top[mask[top]]
        if len(group):
            values = weight[group].float() @ hidden.flatten().float()
            adjusted[group] = apply_penalty(
                values, repetition_penalty, presence_penalty
            ).bfloat16()

    scaled = (adjusted.float() / temperature).bfloat16()
    ids = scaled.argsort(descending=True, stable=True)[:top_k]
    scores = scaled[ids].float()
    if projection is not None:
        weak = resolve_ties(
            ids,
            scores,
            adjusted,
            mask,
            *projection,
            prior,
            repetition_penalty,
            presence_penalty,
        )
    probs = scores.softmax(-1)
    floor = torch.finfo(scores.dtype).min
    filtered = scores.masked_fill(probs < min_p * probs.max(), floor)
    drop = filtered.softmax(-1).cumsum(-1) > top_p
    drop[0] = False
    probs = filtered.masked_fill(drop, floor).softmax(-1)
    words, _ = philox_words(seed, 4 * step, top_k)
    uniforms = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    noise = torch.from_numpy(-np.log(uniforms)).clamp_min_(np.finfo(np.float32).eps / 2)
    rank = int((probs / noise).argmax())
    result = Draw(int(ids[rank]), rank, ids[:5].tolist(), scores[:5].tolist(), weak)
    mode = (
        None
        if projection is not None
        else recheck(scores, mask[ids], uniforms, noise, filtered, probs, top_p, min_p)
    )
    return result, mode


def keep_incremental(prior, checked, mask):
    rank = prior.rank
    before, after = prior.leaders, checked.leaders
    if rank in checked.weak_pairs and 0 < rank < 3 and checked.rank == rank:

        def isolated_pair(scores):
            return (
                scores[rank - 1] > scores[rank] == scores[rank + 1] > scores[rank + 2]
            )

        return (
            before[:rank] == after[:rank]
            and before[rank : rank + 2] == after[rank : rank + 2][::-1]
            and prior.scores[rank] == checked.scores[rank]
            and isolated_pair(prior.scores)
            and isolated_pair(checked.scores)
            and bool(mask[before[rank]] == mask[before[rank + 1]])
        )
    # A mixed-penalty tie between the leaders need not affect a draw from the tail.
    return (
        2 <= rank < 5
        and checked.rank < 2
        and prior.scores[0] == prior.scores[1]
        and bool(mask[before[0]] != mask[before[1]])
        and set(before[:2]) == set(after[:2])
        and before[2 : rank + 1] == after[2 : rank + 1]
    )
