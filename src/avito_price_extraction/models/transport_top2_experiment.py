"""Локальный запуск Transport Top-2 на зафиксированных разбиениях Stage 4."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
from types import SimpleNamespace

import psutil
from threadpoolctl import threadpool_limits

from avito_price_extraction import NONE, SEED, VERTICALS
from avito_price_extraction.data import dialogue_data
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import cross_validation as cv
from avito_price_extraction.models import model_experiments as exp
from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models import transport_top2_report as report
from avito_price_extraction.models.inference import digest, load_frozen
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT


ROOT = ARTIFACTS_DIR / "experiments/transport_top2"
STAGE = ARTIFACTS_DIR / "stage4"
ARCHIVE = ARTIFACTS_DIR / "experiments/oof_analysis"
BEST = exp.Config("E4_C3", ("words", "chars", "neighbors"), C=3.0)
PROTECTED = ("answer.csv", "src/avito_price_extraction/extraction/candidate_generator.py",
             "src/avito_price_extraction/models/inference.py",
             *(f"artifacts/stage{stage}/{name}" for stage in (3, 4)
               for name in ("BEST.joblib", "SIMPLE.joblib", "frozen_config.json")))


@dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    held: tuple[int, ...]


@dataclass(frozen=True)
class Fold:
    outer: Split
    inner: tuple[Split, ...]


def validated_folds(definitions, chats, groups, targets):
    if (definitions["rows"] != list(chats) or definitions["groups"] != list(groups)
            or len(set(groups)) != len(chats)
            or len({c.chat_id for c in chats.values()}) != len(chats)
            or any(not c.chat_id.strip() for c in chats.values())
            or (definitions["outer_seed"], definitions["inner_seed"], definitions["splitter"])
            != (42, 43, "StratifiedGroupKFold")):
        raise ValueError("Разбиения не соответствуют когорте Stage 4 и независимым chat_id")
    strata = {(v, has_price) for v in VERTICALS for has_price in (False, True)}

    def partition(entries, population):
        population = set(population)
        if len(entries) != 3:
            raise ValueError("В каждом уровне ожидаются три фолда")
        seen = set()
        splits = []
        for entry in entries:
            fit, held = tuple(entry["train"]), tuple(entry["held"])
            a, h = set(fit), set(held)
            if (len(a) != len(fit) or len(h) != len(held) or a & h or a | h != population
                    or seen & h or entry["train_groups"] != len(a) or entry["held_groups"] != len(h)):
                raise ValueError("Нарушена изоляция обучающих и отложенных групп")
            for rows in (fit, held):
                if {(chats[i].dialogue.vertical, targets[i] != NONE) for i in rows} != strata:
                    raise ValueError("Разбиение не покрывает восемь зафиксированных страт")
            seen.update(h)
            splits.append(Split(fit, held))
        if seen != population:
            raise ValueError("Отложенные фолды не покрывают когорту")
        return splits

    entries = definitions["folds"]
    outer = partition([entry["outer"] for entry in entries], chats)
    return tuple(Fold(split, tuple(partition(entry["inner"], split.train)))
                 for split, entry in zip(outer, entries, strict=True))


def load_inputs(settings):
    hashes = {path: digest(PROJECT_ROOT / path) for path in settings["inputs_sha256"]}
    if hashes != settings["inputs_sha256"]:
        raise ValueError("Исходные файлы расходятся с зафиксированной версией Experiment 4")
    spec = exp.read_json(STAGE / "frozen_config.json")
    protocol = exp.read_json(STAGE / "protocol.json")
    best = spec["models"]["BEST"]
    base = dict(asdict(BEST), blocks=list(BEST.blocks))
    tau_star = settings["mode_B"]["threshold"]
    if (spec["selected"] != "BEST" or spec["branch"] is not None
            or best["config"] != base or base != protocol["configs"]["BEST"]
            or best["thresholds"] != dict.fromkeys(VERTICALS, tau_star)
            or (protocol["solver"], protocol["max_iter"], protocol["extraction"], SEED)
            != ("liblinear", 500, "composite", 42) or exp.MAX_ITER != 500):
        raise ValueError("Параметры BEST не соответствуют дизайну")
    frozen = load_frozen(STAGE, "BEST")
    if (tuple(frozen["blocks"]) != BEST.blocks or tuple(frozen["encoders"]) != BEST.blocks
            or any(frozen["classifier"].get_params()[key] != value for key, value in
                   {"C": 3.0, "solver": "liblinear", "class_weight": None,
                    "max_iter": 500, "random_state": 42}.items())):
        raise ValueError("Замороженный BEST отличается по блокам или параметрам")
    del frozen
    part, indices, groups, integrity = cv.read_train()
    if integrity != spec["integrity"] or len(indices) != settings["cohort_rows"]:
        raise ValueError("Очищенный train отличается от согласованной когорты")
    raw_rows, _ = dialogue_data.read_split(DATA_DIR, "train")
    chats, targets = {}, {}
    for i, dialogue, target in zip(map(int, indices), part.dialogues, part.targets, strict=True):
        row = raw_rows[i]
        if (not row.valid or target != row.target
                or features.Dialogue.from_messages(row.messages, row.vertical) != dialogue):
            raise ValueError(f"Контракт Stage 2 и текущего inference различается в строке {i}")
        chats[i] = top2.Chat(i, row.chat_id, row.messages, dialogue)
        targets[i] = target
    folds = validated_folds(exp.read_json(STAGE / "splits.json"), chats, groups.tolist(), targets)
    if [len(f.outer.held) for f in folds] != settings["outer_held_sizes"]:
        raise ValueError("Размеры внешнего held расходятся с дизайном")
    return chats, targets, folds


def best_scores(fit_chats, fit_targets, held_chats):
    """Независимые TF-IDF и LR BEST, а held содержит только входы inference."""
    train = exp.LabeledPart([c.dialogue for c in fit_chats], [fit_targets[c.row_index] for c in fit_chats], [])
    held = SimpleNamespace(dialogues=[c.dialogue for c in held_chats])
    has_candidates = any(c.dialogue.candidates for c in held_chats)
    matrices, _ = cv.fit_blocks(train, held if has_candidates else None, BEST.blocks)
    model = cv.fit_lr(BEST, cv.matrix(matrices, BEST.blocks, 0), cv.candidate_labels(train))
    probabilities = model.predict_proba(cv.matrix(matrices, BEST.blocks, 1))[:, 1] if has_candidates else ()
    rankings = {}
    offset = 0
    for chat in held_chats:
        end = offset + len(chat.dialogue.candidates)
        rankings[chat.row_index] = top2.rank(chat, probabilities[offset:end])
        offset = end
    if offset != len(probabilities):
        raise ValueError("Количество оценок не совпадает с количеством кандидатов")
    return rankings


def fit_and_score(split, chats, targets, scorer):
    fit, held = ([chats[i] for i in indices] for indices in (split.train, split.held))
    if (len(fit) != len({c.chat_id for c in fit}) or len(held) != len({c.chat_id for c in held})
            or {c.chat_id for c in fit} & {c.chat_id for c in held}):
        raise ValueError("Пересечение fit и held по chat_id")
    result = scorer(fit, {i: targets[i] for i in split.train}, held)
    if result.keys() != set(split.held):
        raise ValueError("Скоринг не покрыл отложенный фолд")
    return result


def run_fold(fold, a_chats, a_targets, h_chats, *, tau_star, scorer=best_scores, outer_scores=None, save_inner):
    """Второй уровень видит ровно A. В прогнозировании H доступны лишь Chat и scores."""
    a, h = set(fold.outer.train), set(fold.outer.held)
    if (a_chats.keys() != a or a_targets.keys() != a or h_chats.keys() != h
            or a & h or {c.chat_id for c in a_chats.values()} & {c.chat_id for c in h_chats.values()}):
        raise ValueError("Внешние части не изолированы")
    internal = {}
    for n, split in enumerate(fold.inner, 1):
        if set(split.train) | set(split.held) != a or internal.keys() & set(split.held):
            raise ValueError("Внутреннее разбиение выходит за границы внешнего train")
        scored = fit_and_score(split, a_chats, a_targets, scorer)
        save_inner(n, split, scored)
        internal.update(scored)
    training = top2.prepare_training(list(a_chats.values()), internal, a_targets)
    model = top2.fit_reranker(training)
    external = (fit_and_score(fold.outer, a_chats | h_chats, a_targets, scorer)
                if outer_scores is None else outer_scores)
    if external.keys() != h:
        raise ValueError("Внешние прогнозы расходятся с фолдом")
    ordered = list(h_chats.values())
    decisions = top2.paired_decisions(ordered, [external[i] for i in h_chats], model,
                                     training.threshold, tau_star)
    return internal, training, model, external, {
        mode: dict(zip(h_chats, values, strict=True)) for mode, values in decisions.items()
    }


def occurrence_fields(item):
    c = item.candidate
    return {"position": item.position, "candidate": c.text, "score": item.score,
            "message_index": c.message_index, "start": c.start, "end": c.end, "source": c.source}


def archive_rankings(chats, folds, settings):
    """Использует только исходные оценки и сверяет буквальные контрольные ответы."""
    for filename, checksum in settings["archive_sha256"].items():
        if digest(ARCHIVE / filename) != checksum:
            raise ValueError(f"Расходится хеш архива {filename}")
    manifest = exp.read_json(ARCHIVE / "run.json")
    spec = exp.read_json(STAGE / "frozen_config.json")
    pinned = settings["inputs_sha256"]
    protected = {k.replace("\\", "/"): v for k, v in manifest["protected_sha256"].items()}
    if (manifest["splits_sha256"] != pinned["artifacts/stage4/splits.json"]
            or manifest["integrity"] != spec["integrity"] or manifest["config"] != spec["models"]["BEST"]
            or (manifest["seed"], manifest["solver"], manifest["max_iter"]) != (42, "liblinear", 500)
            or not manifest["reference_checks_passed"]
            or len(manifest["folds"]) != len(folds)
            or any(digest(PROJECT_ROOT / path) != checksum for path, checksum in protected.items())):
        raise ValueError("Происхождение архива OOF не подтверждено")
    membership = {}
    for n, (fold, history) in enumerate(zip(folds, manifest["folds"], strict=True), 1):
        if (history["fold_id"], history["fit_dialogues"], history["held_stage4"]) != (
            n, len(fold.outer.train), len(fold.outer.held)
        ):
            raise ValueError("Фолд архива расходится с манифестом Stage 4")
        membership.update(dict.fromkeys(fold.outer.held, n))

    def identity(row):
        i = int(row["row_index"])
        if (i not in chats or row["chat_id"] != chats[i].chat_id
                or row["vertical"] != chats[i].dialogue.vertical or int(row["fold_id"]) != membership[i]):
            raise ValueError("Идентичность строки внешнего архива не подтверждена")
        return i

    saved = defaultdict(dict)
    with gzip.open(ARCHIVE / "oof_candidate_scores.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["evaluation_scope"] != "stage4_oof":
                continue
            i = identity(row)
            position, score = int(row["scored_position"]), float(row["scored_score"])
            candidates = chats[i].dialogue.candidates
            if not 0 <= position < len(candidates) or position in saved[i]:
                raise ValueError("Ошибочная позиция кандидата в архиве")
            fields = occurrence_fields(top2.Occurrence(position, candidates[position], score))
            if any(row[f"scored_{name}"] != str(value) for name, value in fields.items() if name != "score"):
                raise ValueError("Архив и генератор расходятся по тексту или координатам")
            saved[i][position] = score, int(row["rank"])
    rankings = {}
    for i, chat in chats.items():
        candidates = saved[i]
        if candidates.keys() != set(range(len(chat.dialogue.candidates))):
            raise ValueError("Неполный список кандидатов в архиве")
        ranked = top2.rank(chat, [candidates[j][0] for j in range(len(candidates))])
        if any(candidates[item.position][1] != n for n, item in enumerate(ranked, 1)):
            raise ValueError("Архивные ранги расходятся с BEST")
        rankings[i] = ranked
    tau_star = settings["mode_B"]["threshold"]
    seen = set()
    with (ARCHIVE / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["evaluation_scope"] != "stage4_oof":
                continue
            i = identity(row)
            ranked = rankings[i]
            if ranked:
                for name, value in occurrence_fields(ranked[0]).items():
                    if row[f"top_{name}"] != str(value):
                        raise ValueError("Архивный top-1 расходится с восстановленным")
            best, = features.choose_answers(top2.tops([ranked]), tau_star)
            if (i in seen or int(row["candidate_count"]) != len(ranked)
                    or (not ranked and (row["score"] or row["top_candidate"]))
                    or float(row["threshold"]) != tau_star or row["prediction"] != best):
                raise ValueError("Выдача BEST не воспроизводит архив построчно")
            seen.add(i)
    if seen != chats.keys():
        raise ValueError("Архив не покрывает все строки Stage 4")
    return rankings


def write_table(path, rows, *, fields=()):
    rows = list(rows)
    fieldnames = list(dict.fromkeys((*fields, *(key for row in rows for key in row))))
    if path.suffix == ".gz":
        stream = gzip.open(path, "xt", encoding="utf-8", newline="")
    else:
        stream = path.open("x", encoding="utf-8", newline="")
    with stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def id_rows(chats, indices):
    return [{"row_index": i, "chat_id": chats[i].chat_id} for i in indices]


def rows_hash(chats, indices):
    raw = json.dumps(id_rows(chats, indices), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_scores(output, prefix, chats, split, rankings, outer, inner=None):
    base = {"outer_fold": outer, "inner_fold": inner}
    fit_file = output / f"{prefix}_fit.csv.gz"
    held_file = output / f"{prefix}_held.csv.gz"
    scores_file = output / f"{prefix}_scores.csv.gz"
    write_table(fit_file, id_rows(chats, split.train))
    write_table(held_file, (
        {**base, "row_index": i, "chat_id": chats[i].chat_id, "vertical": chats[i].dialogue.vertical,
         "candidate_count": len(rankings[i])}
        for i in split.held
    ))
    write_table(scores_file, (
        {**base, "row_index": i, "chat_id": chats[i].chat_id, "vertical": chats[i].dialogue.vertical,
         "rank": rank, **occurrence_fields(item)}
        for i in split.held for rank, item in enumerate(
            rankings[i] if inner is None or chats[i].dialogue.vertical == top2.TRANSPORT else rankings[i][:1], 1)
    ), fields=(*base, "row_index", "chat_id", "vertical", "rank", "position", "candidate", "score",
               "message_index", "start", "end", "source"))
    return {
        **base, "fit_ids_sha256": rows_hash(chats, split.train), "held_ids_sha256": rows_hash(chats, split.held),
        "fit_chats": len(split.train), "held_chats": len(split.held),
        "files_sha256": {p.name: digest(p) for p in (fit_file, held_file, scores_file)},
    }


def decision_rows(chats, membership, rankings, decisions):
    for i, chat in chats.items():
        ranked = rankings[i]
        record = {"row_index": i, "chat_id": chat.chat_id, "vertical": chat.dialogue.vertical,
                  "outer_fold": membership[i], **asdict(decisions[i])}
        for n in (1, 2):
            if len(ranked) >= n:
                record.update({f"top{n}_{key}": val for key, val in occurrence_fields(ranked[n - 1]).items()})
        yield record


def protected_hashes():
    return {path: digest(PROJECT_ROOT / path) for path in PROTECTED}


def environment():
    return {"python": platform.python_version(), **{name: version(name) for name in
            ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "psutil")}}


def code_hashes():
    folder = PROJECT_ROOT / "src/avito_price_extraction"
    paths = sorted(folder.rglob("*.py"))
    return {p.relative_to(PROJECT_ROOT).as_posix(): digest(p) for p in paths}


def peak_rss_bytes():
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def run(output, settings, chats, targets, folds, archived, archive_status):
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    initial_hashes = protected_hashes()
    sources = code_hashes()
    exp.write_json(output / "config.json", settings)
    exp.write_json(output / "provenance.json", {
        "config_sha256": digest(output / "config.json"), "environment": environment(),
        "code_sha256": sources, "input_sha256": settings["inputs_sha256"], "archive": archive_status,
        "protected_sha256": initial_hashes, "feature_names": top2.FEATURE_NAMES,
    })
    tau_star = settings["mode_B"]["threshold"]
    pooled_scores, membership, fit_ranges = {}, {}, {}
    pooled = {mode: {} for mode in report.REGIME_NAMES}
    fold_runs = []
    with threadpool_limits(limits=1):
        for n, fold in enumerate(folds, 1):
            start_fold = time.perf_counter()
            print(f"Transport Top-2: внешний фолд {n}/3", flush=True)
            inner = []

            def save_inner(k, split, scored):
                inner.append(write_scores(output, f"outer{n}_inner{k}", chats, split, scored, n, k))

            a, h = ({i: chats[i] for i in side} for side in (fold.outer.train, fold.outer.held))
            a_targets = {i: targets[i] for i in a}
            supplied = None if archived is None else {i: archived[i] for i in h}
            internal, training, model, external, decisions = run_fold(
                fold, a, a_targets, h, tau_star=tau_star, outer_scores=supplied, save_inner=save_inner,
            )
            external_manifest = write_scores(output, f"outer{n}", chats, fold.outer, external, n)
            fit_file = output / f"outer{n}_reranker_fit.csv.gz"
            actual_fit = training.fit_rows if model is not None else ()
            write_table(fit_file, id_rows(chats, actual_fit), fields=("row_index", "chat_id"))
            s2 = training.matrix[:, top2.FEATURE_NAMES.index("second_score")]
            support = (float(s2.min()), float(s2.max())) if actual_fit else None
            fit_ranges.update(dict.fromkeys(h, support))
            manifest = {
                "outer_fold": n, "inner": inner, "external": external_manifest, "tau_A": training.threshold,
                "threshold_label_ids_sha256": rows_hash(chats, fold.outer.train),
                "fit_pairs": len(actual_fit), "selected_pairs": len(training.labels),
                "selected_exact_top1": training.labels.count(0), "selected_exact_top2": training.labels.count(1),
                "fallback": model is None, "fit_s2_range": support, "fit_ids_sha256": rows_hash(chats, actual_fit),
                "fit_file": fit_file.name, "fit_file_sha256": digest(fit_file),
                "model": None if model is None else {"coef": model.coef_[0].tolist(),
                                                     "intercept": float(model.intercept_[0])},
                "seconds": time.perf_counter() - start_fold,
            }
            exp.write_json(output / f"outer{n}_manifest.json", manifest)
            membership.update(dict.fromkeys(h, n))
            pooled_scores.update(external)
            for mode in pooled:
                pooled[mode].update(decisions[mode])
            fold_runs.append((fold, internal, training.threshold, manifest))

    if (membership.keys() != chats.keys() or pooled_scores.keys() != chats.keys()
            or any(pool.keys() != chats.keys() for pool in pooled.values())):
        raise ValueError("Итоговые внешние прогнозы должны покрывать всю когорту")
    for i in chats:
        a, b = pooled["A"][i], pooled["B"][i]
        if a.eligible and b.eligible and a.swapped != b.swapped:
            raise ValueError("Режимы разошлись в решении на общей допустимой паре")
    prediction_hashes = {}
    for mode, decisions in pooled.items():
        path = output / f"predictions_{mode}.csv.gz"
        write_table(path, decision_rows(chats, membership, pooled_scores, decisions))
        prediction_hashes[path.name] = digest(path)
    exp.write_json(output / "predictions_manifest.json", prediction_hashes)
    # Только после записи обоих наборов внешних прогнозов доступны все метки для отчёта.
    metrics(output, settings, chats, targets, membership, pooled_scores, pooled, fold_runs, fit_ranges)
    if protected_hashes() != initial_hashes or code_hashes() != sources:
        raise ValueError("Исходные файлы или код изменились во время прогона")
    exp.write_json(output / "run.json", {
        "status": "complete", "archive": archive_status, "cohort_rows": len(chats),
        "inner_best_fits": sum(len(f.inner) for f in folds), "outer_best_fits": len(folds) if archived is None else 0,
        "reranker_fits": sum(not m["fallback"] for _, _, _, m in fold_runs),
        "provenance_sha256": digest(output / "provenance.json"),
        "wall_seconds": time.perf_counter() - started, "peak_rss_bytes": peak_rss_bytes(),
        "output_bytes_before_run_log": sum(p.stat().st_size for p in output.iterdir()),
    })


def metrics(output, settings, chats, targets, membership, rankings, pooled, fold_runs, fit_ranges):
    tau_star = settings["mode_B"]["threshold"]
    intervals = report.paired_bootstrap(list(chats.values()), membership, targets, pooled, **settings["bootstrap"])
    diagnostics = []
    tau_by_row = {}
    for n, (fold, internal, tau_a, _) in enumerate(fold_runs, 1):
        a, h = ([chats[i] for i in side] for side in (fold.outer.train, fold.outer.held))
        tau_by_row.update(dict.fromkeys(fold.outer.held, tau_a))
        for scope, rows, scores, ranges, decisions in (
            ("inner_oof", a, internal, {}, None), ("outer_held", h, rankings, fit_ranges, pooled),
        ):
            stats = report.pair_diagnostics(rows, scores, targets, dict.fromkeys((c.row_index for c in rows), tau_a),
                                            tau_star, ranges, decisions)
            diagnostics.extend({"scope": scope, "outer_fold": n, "tau_A": tau_a, "tau_star": tau_star,
                                "slice": key, **values} for key, values in stats.items())
    stats = report.pair_diagnostics(list(chats.values()), rankings, targets, tau_by_row, tau_star, fit_ranges, pooled)
    diagnostics.extend({"scope": "outer_oof", "outer_fold": "all", "tau_A": None, "tau_star": tau_star,
                        "slice": key, **values} for key, values in stats.items())
    write_table(output / "pair_diagnostics.csv", diagnostics)
    for mode, decisions in pooled.items():
        overall = report.paired_metrics(list(chats.values()), decisions, targets, rankings)
        per_fold = []
        for n, (fold, _, tau_a, _) in enumerate(fold_runs, 1):
            h = [chats[i] for i in fold.outer.held]
            per_fold.append({"outer_fold": n, "threshold": tau_a if mode == "A" else tau_star,
                             **report.paired_metrics(h, decisions, targets, rankings)})
        write_table(output / f"transitions_{mode}.csv", report.transition_table(chats, membership, decisions, targets))
        result = {"mode": mode, "policy": report.REGIME_NAMES[mode], "overall": overall,
                  "folds": per_fold, "bootstrap_95": intervals[mode]}
        if mode == "A":
            result["decision"] = report.acceptance(overall, per_fold, intervals[mode])
        exp.write_json(output / f"metrics_{mode}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true", help="Проверка артефактов без обучения")
    mode.add_argument("--run-id", help="Имя нового подкаталога полного запуска")
    args = parser.parse_args()
    if args.run_id and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("--run-id должен быть именем нового подкаталога")
    if args.run_id and (ROOT / args.run_id).exists():
        parser.error("Каталог запуска уже существует")
    settings = exp.read_json(ROOT / "config.json")
    before = protected_hashes()
    try:
        chats, targets, folds = load_inputs(settings)
        try:
            archive = archive_rankings(chats, folds, settings)
        except (OSError, ValueError, KeyError) as error:
            archive = None
            status = {"source": "refit", "reason": str(error)}
        else:
            status = {"source": "verified_archive", "sha256": settings["archive_sha256"],
                      "rows": len(chats), "scores": sum(map(len, archive.values()))}
        if args.check_inputs:
            print(json.dumps({"cohort_rows": len(chats), "outer_held": [len(f.outer.held) for f in folds],
                              "inner_splits": sum(len(f.inner) for f in folds), "external_scores": status},
                             ensure_ascii=False, indent=2))
        else:
            run(ROOT / args.run_id, settings, chats, targets, folds, archive, status)
    finally:
        if before != protected_hashes():
            raise ValueError("Нарушена целостность защищённых файлов")


if __name__ == "__main__":
    main()
