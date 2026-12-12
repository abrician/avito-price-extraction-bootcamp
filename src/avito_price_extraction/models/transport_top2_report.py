"""Отчётный слой Experiment 4. Получает метки после сохранения прогнозов."""

from collections import Counter, defaultdict
from math import isclose

import numpy as np

from avito_price_extraction import NONE, VERTICALS
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.models import transport_top2 as top2


REGIME_NAMES = {"A": "nested_oof", "B": "conditional_on_historical_threshold"}


def paired_metrics(chats, decisions, targets, rankings):
    labels = {c.row_index: (c.dialogue.vertical, targets[c.row_index]) for c in chats}
    best = {i: decisions[i].best for i in labels}
    variant = {i: decisions[i].variant for i in labels}
    oracle = {i: target if target != NONE and any(
        item.candidate.text == target for item in rankings[i]) else NONE for i, (_, target) in labels.items()}
    reference, result = metric(labels, best), metric(labels, variant)
    ceiling = metric(labels, oracle)
    counts = {}
    for vertical in VERTICALS:
        rows = [i for i, (v, _) in labels.items() if v == vertical]
        counts[vertical] = transitions(rows, decisions, targets)
        p, q = (m["verticals"][vertical] for m in (reference, result))
        if (p["P"] != q["P"] or p["T"] != q["T"]
                or q["C"] - p["C"] != counts[vertical]["fixed"] - counts[vertical]["new_errors"]
                or (vertical != top2.TRANSPORT and counts[vertical]["swaps"])):
            raise ValueError("Нарушена парность метрик")
        ceiling["verticals"][vertical]["candidate_coverage"] = (
            ceiling["verticals"][vertical]["C"] / p["T"] if p["T"] else None
        )
    delta = result["verticals"][top2.TRANSPORT]["f1"] - reference["verticals"][top2.TRANSPORT]["f1"]
    macro = result["macro_f1"] - reference["macro_f1"]
    if not isclose(macro, delta / 4, abs_tol=1e-14):
        raise ValueError("Дельта Macro-F1 не равна четверти дельты Transport")
    return {"best": reference, "variant": result, "oracle": ceiling, "delta_f1_transport": delta,
            "delta_macro_f1": macro, "transitions": transitions(labels, decisions, targets),
            "transitions_by_vertical": counts}


def transitions(rows, decisions, targets):
    counts = Counter(dict.fromkeys(("fixed", "new_errors", "swaps", "wrong_to_wrong", "issued"), 0))
    for i in rows:
        d = decisions[i]
        best, variant = d.best == targets[i], d.variant == targets[i]
        if ((d.best == NONE) != (d.variant == NONE)) or (d.best != d.variant) != d.swapped:
            raise ValueError("Нарушена маска выдачи или число перестановок")
        counts["fixed"] += not best and variant
        counts["new_errors"] += best and not variant
        counts["swaps"] += d.swapped
        counts["wrong_to_wrong"] += d.swapped and not best and not variant
        counts["issued"] += d.best != NONE
    return dict(counts)


def transition_table(chats, folds, decisions, targets):
    def outcome(prediction, target):
        if target == prediction:
            return "correct_none" if target == NONE else "exact_price"
        if target == NONE:
            return "false_positive"
        return "false_negative" if prediction == NONE else "wrong_price"

    counts = Counter()
    for i, chat in chats.items():
        decision, target = decisions[i], targets[i]
        best, variant = outcome(decision.best, target), outcome(decision.variant, target)
        for fold in (str(folds[i]), "all"):
            counts[fold, chat.dialogue.vertical, best, variant, decision.swapped] += 1
    return [{"outer_fold": fold, "vertical": vertical, "best_outcome": best,
             "variant_outcome": variant, "swapped": swapped, "chats": count}
            for (fold, vertical, best, variant, swapped), count in sorted(counts.items())]


def paired_bootstrap(chats, folds, targets, decisions, *, samples=10_000, seed=42):
    """Стратифицированные по фолду кратности chat_id общие для обеих пар прогнозов."""
    groups = defaultdict(dict)
    membership = {}
    modes = tuple(REGIME_NAMES)
    for chat in chats:
        i, group = chat.row_index, chat.chat_id
        fold = folds[i]
        if membership.setdefault(group, fold) != fold:
            raise ValueError("chat_id встречается в двух внешних фолдах")
        totals = groups[fold].setdefault(group, np.zeros((len(modes), 2), dtype=np.int64))
        if chat.dialogue.vertical == top2.TRANSPORT:
            target = targets[i]
            for j, mode in enumerate(modes):
                decision = decisions[mode][i]
                if (decision.best == NONE) != (decision.variant == NONE):
                    raise ValueError("Bootstrap требует общей маски выдачи")
                totals[j, 0] += int(target != NONE) + int(decision.best != NONE)
                totals[j, 1] += int(decision.variant == target) - int(decision.best == target)
    matrices = [np.array([groups[f][group] for group in sorted(groups[f])]) for f in sorted(groups)]
    rng = np.random.default_rng(seed)
    deltas = np.empty((samples, len(modes)))
    # Достаточные статистики Transport. Тождество ΔMacro-F1 = ΔTransport/4
    # уже проверено для пар с общей маской и неизменными остальными вертикалями.
    for k in range(samples):
        p_t_and_dc = np.zeros((len(modes), 2), dtype=np.int64)
        for matrix in matrices:
            indices = rng.integers(len(matrix), size=len(matrix))
            multiplicities = np.bincount(indices, minlength=len(matrix))
            p_t_and_dc += (multiplicities @ matrix.reshape(len(matrix), -1)).reshape(len(modes), 2)
        denominator, delta_c = p_t_and_dc.T
        deltas[k] = np.divide(2 * delta_c, denominator, out=np.zeros(len(modes)), where=denominator != 0)
    intervals = np.quantile(deltas, [0.025, 0.975], axis=0).T
    return {mode: {"replicates": samples, "seed": seed, "unit": "chat_id", "stratified_by": "outer_fold",
                   "delta_f1_transport": bounds.tolist(), "delta_macro_f1": (bounds / 4).tolist()}
            for mode, bounds in zip(modes, intervals, strict=True)}


def acceptance(mode_a, folds, interval):
    conditions = {
        "positive_transport_delta": mode_a["delta_f1_transport"] > 0,
        "positive_transport_ci_lower": interval["delta_f1_transport"][0] > 0,
        "at_least_two_improved_folds": sum(m["delta_f1_transport"] > 0 for m in folds) >= 2,
        "other_verticals_unchanged": all(
            values["swaps"] == 0 for v, values in mode_a["transitions_by_vertical"].items() if v != top2.TRANSPORT
        ),
        "more_fixes_than_new_errors": mode_a["transitions"]["fixed"] > mode_a["transitions"]["new_errors"],
    }
    return {"accepted": all(conditions.values()), "conditions": conditions}


def pair_diagnostics(chats, rankings, targets, tau_a, tau_star, fit_score_range, decisions=None):
    pairs = []
    for chat in chats:
        i = chat.row_index
        ranked = rankings[i]
        pair = top2.structural_pair(chat, ranked)
        if pair is None:
            continue
        threshold_a = tau_a[i]
        a, b = top2.eligible(pair, threshold_a), top2.eligible(pair, tau_star)
        pref = top2.preference(pair, targets[i])
        reason = "defined"
        if pref is None:
            reason = ("none_target" if targets[i] == NONE else "target_below_top2"
                      if any(p.candidate.text == targets[i] for p in ranked[2:]) else "generation_miss")
        pairs.append((i, pair, top2.pair_signals(chat, pair), pref, a, b, reason))
    subsets = defaultdict(list)
    for entry in pairs:
        pair_row, pair, signals, pref, a, b, _ = entry
        subsets["structural"].append(entry)
        if pref is not None:
            subsets["L"].append(entry)
        for mode, admitted, threshold in (("A", a, tau_a[pair_row]), ("B", b, tau_star)):
            if admitted:
                subsets[f"G_{mode}"].append(entry)
                if pref is not None:
                    subsets[f"L_and_G_{mode}"].append(entry)
                subsets[f"G_{mode}/top2_{'later' if signals.vector[2] > 0 else 'earlier'}"].append(entry)
                subsets[f"G_{mode}/agreement_{int(signals.agreement)}"].append(entry)
                subsets[f"G_{mode}/comparable_{int(signals.comparable)}"].append(entry)
            else:
                key = "top1_only" if pair[0].score > threshold else "neither"
                subsets[f"{mode}/{key}"].append(entry)
        if a or b:
            subsets["both" if a and b else "A_only" if a else "B_only"].append(entry)

    required = ("structural", "L", "G_A", "G_B", "L_and_G_A", "L_and_G_B", "both", "A_only", "B_only",
                "A/top1_only", "A/neither", "B/top1_only", "B/neither",
                *(f"G_{mode}/{key}" for mode in REGIME_NAMES for key in
                  ("top2_later", "top2_earlier", "agreement_0", "agreement_1", "comparable_0", "comparable_1")))
    result = {}
    for key in required:
        entries = subsets[key]
        reasons = Counter(r[6] for r in entries)
        top1, top2_count = (sum(r[3] == label for r in entries) for label in (0, 1))
        scores = [[p[0].score, p[1].score, p[0].score - p[1].score] for _, p, *_ in entries]
        stats = {"pairs": len(entries), "exact_top1": top1, "exact_top2": top2_count,
                 "top2_share_in_L": top2_count / (top1 + top2_count) if top1 + top2_count else None,
                 **{reason: reasons[reason] for reason in ("none_target", "target_below_top2", "generation_miss")}}
        if scores:
            for percentile, values in zip((10, 50, 90), np.percentile(scores, [10, 50, 90], axis=0), strict=True):
                stats.update({f"{name}_p{percentile}": float(value) for name, value in
                              zip(("s1", "s2", "gap"), values, strict=True)})
        for signal in ("agreement", "comparable", "repeat", "seller_acceptance", "seller_refusal"):
            stats[f"{signal}_pairs"] = sum(getattr(r[2], signal) for r in entries)
        outside = sum(fit_score_range.get(i) is not None and
                      not fit_score_range[i][0] <= pair[1].score <= fit_score_range[i][1]
                      for i, pair, *_ in entries)
        in_support_check = sum(fit_score_range.get(i) is not None for i, *_ in entries)
        stats["s2_outside_fit"] = outside
        stats["s2_support_check_pairs"] = in_support_check
        stats["s2_outside_fit_share"] = outside / in_support_check if in_support_check else None
        if decisions is not None:
            for mode, prediction in decisions.items():
                stats.update({f"{mode}_{name}": count for name, count in
                              transitions((r[0] for r in entries), prediction, targets).items()})
        result[key] = stats
    return result
