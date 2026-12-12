"""Финальный fit Transport Top-2 на трёх внешних OOF-фолдах BEST."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models import transport_top2_artifact as artifact
from avito_price_extraction.models import transport_top2_experiment as prior
from avito_price_extraction.models.inference import digest
from avito_price_extraction.paths import PROJECT_ROOT


OUTPUT = prior.ARTIFACTS_DIR / "production/transport_top2"
PREFLIGHT = OUTPUT / "experiment-05-v1/preflight.json"
REFERENCE = prior.ROOT / "run-01"
COHORT_ROWS, EXCLUDED_ROWS, EMPTY_ROWS = 19855, 21, 8255
FOLD_SCORES = (10068, 10268, 10294)
REVISION = "4844d3b70a37ba351520659e2f70d735570e2b97"
REFERENCE_HASHES = {
    "config.json": "e9072b152770a87b664effc611d91e35927c97c91ed01298cd7f03e92b6b47b1",
    "run.json": "a49ee02b753fc2b7b5fdfb127a10dd1c609416d011b10adb70dfdf8bf0e9764d",
    "provenance.json": "779477980c262345da3fc909f234365774897381c37021068d185e674f40fe06",
    "outer1_manifest.json": "3baa999e3097b65da413b4a84d455c8db711e300ca5e285f4a393beecab449eb",
    "outer2_manifest.json": "a297360da273972a142d74d89f2aac0357a7a4d5e5138dd07af612813cd5aea1",
    "outer3_manifest.json": "e5dd0f991d864c452895bfda0589a5ab982739ac7defb7ed55b2f5ace9598681",
}
STAGE2_HASHES = {
    "fit_features.jsonl.gz": "800132c225b2b164a90c985b238ee02f53f9358ac24acb16628495f49c3f679f",
    "fit_labels.jsonl.gz": "3f3705a295697390c9c2a36e470cd14e2bc9aa70de85ed9ceaa5212b97631c63",
    "dev_features.jsonl.gz": "f290cd6e5fbac0b28d5efb6e7fa08bdcdfd9b6f9b922d9e93d6799af214aa20b",
    "dev_labels.jsonl.gz": "46d10a34509e74f6e1245c327808f40690493d1acb6fc70d04d45e63ae779d73",
}
PREFLIGHT_SHA256 = "8d0fd16808462eff11ece63f381d69da46cb2cf1bd24479e2a96e428e28bd360"


def project_hashes(base, hashes):
    return {(base / name).relative_to(PROJECT_ROOT).as_posix(): checksum for name, checksum in hashes.items()}


def check_hashes(hashes):
    for path, checksum in hashes.items():
        if digest(PROJECT_ROOT / path) != checksum:
            raise ValueError(f"Расходится сохранённый SHA-256: {path}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_gzip_table(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, strict=True)


def frozen_preflight():
    if digest(PREFLIGHT) != PREFLIGHT_SHA256:
        raise ValueError("Отчёт согласованного preflight изменился")
    report = read_json(PREFLIGHT)
    if (report["blocking_findings"] != ["raw_train_validation_overlap"]
            or report["rows"]["stage4"] != COHORT_ROWS or report["rows"]["excluded_from_stage4"] != EXCLUDED_ROWS
            or any(tally["keys"] for tally in report["stage4_direct"].values())
            or report["connected_components_over_full_train_and_validation"]["mixed_stage4_components"] != 0):
        raise ValueError("Preflight не подтверждает согласованное исключение для Stage 4")
    return report


def mirror_fold(n, split, chats):
    """Восстанавливает все позиции и пустые ранжирования из заверенной копии run-01."""
    name = f"outer{n}"
    manifest = read_json(REFERENCE / f"{name}_manifest.json")["external"]
    paths = {part: f"{name}_{part}.csv.gz" for part in ("fit", "held", "scores")}
    checksums = manifest["files_sha256"]
    if (set(checksums) != set(paths.values()) or manifest["outer_fold"] != n or manifest["inner_fold"] is not None
            or (manifest["fit_chats"], manifest["held_chats"]) != (len(split.train), len(split.held))
            or manifest["fit_ids_sha256"] != prior.rows_hash(chats, split.train)
            or manifest["held_ids_sha256"] != prior.rows_hash(chats, split.held)):
        raise ValueError(f"Расходится манифест внешнего фолда {n}")
    checksums = project_hashes(REFERENCE, checksums)
    check_hashes(checksums)
    for row, i in zip(read_gzip_table(REFERENCE / paths["fit"]), split.train, strict=True):
        if row != {"row_index": str(i), "chat_id": chats[i].chat_id}:
            raise ValueError(f"Состав fit фолда {n} расходится с Stage 4")
    for row, i in zip(read_gzip_table(REFERENCE / paths["held"]), split.held, strict=True):
        chat = chats[i]
        expected = {"outer_fold": str(n), "inner_fold": "", "row_index": str(i), "chat_id": chat.chat_id,
                    "vertical": chat.dialogue.vertical, "candidate_count": str(len(chat.dialogue.candidates))}
        if row != expected:
            raise ValueError(f"Состав held фолда {n} расходится с Stage 4")
    saved = defaultdict(list)
    for row in read_gzip_table(REFERENCE / paths["scores"]):
        i = int(row["row_index"])
        saved[i].append(row)
    if not saved.keys() <= set(split.held):
        raise ValueError(f"Внешние scores фолда {n} выходят за границы held")
    rankings = {}
    for i in split.held:
        chat = chats[i]
        scores = {int(row["position"]): float(row["score"]) for row in saved[i]}
        if len(saved[i]) != len(scores) or scores.keys() != set(range(len(chat.dialogue.candidates))):
            raise ValueError(f"Фолд {n} содержит пропуски или дубли позиций кандидатов")
        ranked = top2.rank(chat, [scores[pos] for pos in range(len(scores))])
        for rank, (row, item) in enumerate(zip(saved[i], ranked, strict=True), 1):
            expected = {"outer_fold": n, "inner_fold": "", "row_index": i, "chat_id": chat.chat_id,
                        "vertical": chat.dialogue.vertical, "rank": rank, **prior.occurrence_fields(item)}
            if row != {key: str(value) for key, value in expected.items()}:
                raise ValueError(f"Внешние scores фолда {n} расходятся с порядком и координатами кандидатов")
        rankings[i] = ranked
    return rankings, checksums


def load_oof():
    preflight = frozen_preflight()
    pinned = (project_hashes(REFERENCE, REFERENCE_HASHES)
              | project_hashes(prior.ARTIFACTS_DIR / "stage2", STAGE2_HASHES))
    check_hashes(pinned)
    settings = read_json(REFERENCE / "config.json")
    provenance = read_json(REFERENCE / "provenance.json")
    reference_run = read_json(REFERENCE / "run.json")
    if (reference_run["provenance_sha256"] != REFERENCE_HASHES["provenance.json"]
            or provenance["config_sha256"] != REFERENCE_HASHES["config.json"]
            or reference_run["status"] != "complete" or reference_run["outer_best_fits"] != 0
            or provenance["input_sha256"] != settings["inputs_sha256"]
            or provenance["archive"]["sha256"] != settings["archive_sha256"]
            or list(top2.FEATURE_NAMES) != provenance["feature_names"]
            or prior.environment() != provenance["environment"]):
        raise ValueError("Experiment 4, рабочее окружение или архив не соответствуют зафиксированной версии")
    for path in ("data/train.csv", "artifacts/stage1/train_split.json", "artifacts/stage4/splits.json"):
        if preflight["input_sha256"][path] != settings["inputs_sha256"][path]:
            raise ValueError("Входы обучения расходятся с согласованным preflight")
    pinned |= settings["inputs_sha256"] | provenance["protected_sha256"] | provenance["code_sha256"]
    check_hashes(pinned)
    chats, targets, folds = prior.load_inputs(settings)
    excluded = set(range(preflight["rows"]["raw_train"])) - chats.keys()
    if len(chats) != COHORT_ROWS or len(excluded) != EXCLUDED_ROWS or list(chats) != sorted(chats):
        raise ValueError("Восстановленная когорта расходится с согласованной Stage 4")

    primary = project_hashes(prior.ARCHIVE, settings["archive_sha256"])
    try:
        check_hashes(primary)
    except (OSError, ValueError) as error:
        alternate_reason = str(error)
        archive = None
    else:
        alternate_reason = None
        archive = prior.archive_rankings(chats, folds, settings)
        pinned |= primary
        with (prior.ARCHIVE / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            excluded_rows = [int(row["row_index"]) for row in csv.DictReader(stream)
                             if row["evaluation_scope"] == "excluded_from_stage4"]
        if len(excluded_rows) != EXCLUDED_ROWS or set(excluded_rows) != excluded:
            raise ValueError("Список excluded_from_stage4 в архиве расходится с когортой")

    rankings, membership, fold_sources = {}, {}, []
    for n, (fold, count) in enumerate(zip(folds, FOLD_SCORES, strict=True), 1):
        mirror, hashes = mirror_fold(n, fold.outer, chats)
        pinned |= hashes
        if archive is not None and any(archive[i] != ranked for i, ranked in mirror.items()):
            raise ValueError(f"Основной OOF и копия расходятся по вхождениям фолда {n}")
        if sum(map(len, mirror.values())) != count or rankings.keys() & mirror.keys():
            raise ValueError(f"Покрытие внешнего фолда {n} расходится с дизайном")
        rankings.update(mirror if archive is None else {i: archive[i] for i in mirror})
        membership.update(dict.fromkeys(mirror, n))
        fold_sources.append({
            "fold": n, "fit_dialogues": len(fold.outer.train), "held_dialogues": len(fold.outer.held),
            "fit_ids_sha256": prior.rows_hash(chats, fold.outer.train),
            "held_ids_sha256": prior.rows_hash(chats, fold.outer.held), "scores": count,
            "copy_files_sha256": hashes,
        })
    if rankings.keys() != chats.keys() or sum(not row for row in rankings.values()) != EMPTY_ROWS:
        raise ValueError("Внешние фолды расходятся с общим покрытием OOF")
    archive_report = {"source": "run-01 external copy" if archive is None else "oof_analysis stage4_oof",
                      "primary_sha256": primary, "copy_matches_primary": archive is not None,
                      "primary_unavailable_reason": alternate_reason, "folds": fold_sources,
                      "score_rows": sum(FOLD_SCORES), "control_answers_verified": len(chats) if archive else None}
    return chats, targets, rankings, membership, archive_report, pinned


def array_digest(values, dtype):
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes(order="C")).hexdigest()


def distribution(values):
    if len(values) == 0:
        return None
    return dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "max"),
                    np.quantile(values, [0, .1, .25, .5, .75, .9, 1]).tolist(), strict=True))


def summarize_training(training, chats, targets, rankings, membership):
    fit_pairs, counts, fit_composition = [], defaultdict(Counter), {}
    for i, chat in chats.items():
        pair = top2.structural_pair(chat, rankings[i])
        if pair is None:
            continue
        label = top2.preference(pair, targets[i])
        fit, star = (top2.eligible(pair, cut) for cut in (training.threshold, artifact.TAU_STAR))
        fold = membership[i]
        for key in (str(fold), "all"):
            counts[key].update(structural=1, G_fit=int(fit), G_star=int(star), G_both=int(fit and star),
                               L=int(label is not None), L_and_G_star=int(star and label is not None))
            if fit and label is not None:
                counts[key][f"fit_class_{label}"] += 1
        if fit and label is not None:
            fit_composition[i] = label
            fit_pairs.append({"row_index": i, "outer_fold": fold, "top1_position": pair[0].position,
                              "top2_position": pair[1].position, "label": label})
    if list(fit_composition.items()) != list(zip(training.fit_rows, training.labels, strict=True)):
        raise ValueError("Зафиксированный список пар расходится с матрицей fit")
    if training.matrix.dtype != np.float64 or not np.isfinite(training.matrix).all():
        raise ValueError("Нарушена схема матрицы fit")
    for count in counts.values():
        count["L_and_G_fit"] = count["fit_class_0"] + count["fit_class_1"]
        count["G_fit_minus_G_star"] = count["G_fit"] - count["G_star"]
    matrix = training.matrix
    summary = {"cohort_rows": len(chats), "excluded_from_stage4": EXCLUDED_ROWS,
               "empty_rankings": sum(not row for row in rankings.values()),
               "tau_fit": training.threshold, "tau_star": artifact.TAU_STAR, "counts": counts,
               "fit_score_distribution": {"second_score": distribution(matrix[:, 1]),
                                          "score_gap": distribution(matrix[:, 0]),
                                          "first_score": distribution(matrix[:, 0] + matrix[:, 1])},
               "fit_matrix_sha256": array_digest(matrix, "<f8"),
               "fit_labels_sha256": array_digest(training.labels, "u1")}
    return summary, fit_pairs


def compare_estimators(reference, repeated, matrix):
    artifact.verify_estimator(reference)
    artifact.verify_estimator(repeated)
    probe = matrix[:min(32, len(matrix))]
    for first, second in ((reference.coef_, repeated.coef_), (reference.intercept_, repeated.intercept_),
                          (reference.predict_proba(probe), repeated.predict_proba(probe))):
        np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(reference.predict_proba(probe)[:, 1] > top2.SWAP_THRESHOLD,
                                  repeated.predict_proba(probe)[:, 1] > top2.SWAP_THRESHOLD)


def git_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()


def run(run_id, *, verify=False):
    started = time.perf_counter()
    destination = OUTPUT / run_id
    if destination.exists() != verify:
        raise ValueError("Для fit нужен новый каталог, для воспроизведения — опубликованная версия")
    best = artifact.best_binding(prior.STAGE)
    sources = {name: checksum for name, checksum in prior.code_hashes().items() if name.endswith((
        "transport_top2.py", "transport_top2_train.py", "transport_top2_artifact.py", "transport_top2_preflight.py",
        "transport_top2_experiment.py", "cross_validation.py", "oof_error_analysis.py", "model_experiments.py",
        "candidate_features.py", "candidate_generator.py", "inference.py", "dialogue_data.py", "metrics.py",
    ))}
    with threadpool_limits(limits=1):
        chats, targets, rankings, membership, provenance, pinned = load_oof()
        training = top2.prepare_training(list(chats.values()), rankings, targets)
        summary, pairs = summarize_training(training, chats, targets, rankings, membership)
        if verify:
            reference = artifact.load_reranker(destination, best)
            manifest = read_json(destination / "manifest.json")
            if (digest(destination / "training_summary.json") != manifest["training_summary_sha256"]
                    or digest(destination / "fit_pairs.csv") != manifest["fit_pairs_sha256"]
                    or summary != read_json(destination / "training_summary.json")
                    or pinned != manifest["input_sha256"] or sources != manifest["training_code_sha256"]
                    or provenance != manifest["oof"] or prior.environment() != manifest["environment"]):
                raise ValueError("Повторный запуск получил другие входы или состав fit")
            with (destination / "fit_pairs.csv").open(encoding="utf-8", newline="") as stream:
                if list(csv.DictReader(stream)) != [{k: str(v) for k, v in row.items()} for row in pairs]:
                    raise ValueError("Повторная сборка пар расходится с сохранённой")
            compare_estimators(reference, top2.fit_reranker(training), training.matrix)
            check_hashes(pinned | sources)
            return {"status": "reproduced", "run_id": run_id, "fit_pairs": len(pairs),
                    "coefficients_intercept_probabilities_and_decisions": "exact_match",
                    "wall_seconds": time.perf_counter() - started}

        model = top2.fit_reranker(training)
        artifact.verify_estimator(model)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT, prefix=f".{run_id}-") as temporary:
            pending = Path(temporary) / run_id
            pending.mkdir()
            joblib.dump(model, pending / "reranker.joblib", compress=3)
            prior.write_table(pending / "fit_pairs.csv", pairs)
            prior.exp.write_json(pending / "training_summary.json", summary)
            manifest = {
                "experiment": 5, "run_id": run_id, "baseline_revision": REVISION, "git_head": git_revision(),
                "training_command": f"python -B -m avito_price_extraction.models.transport_top2_train --run-id {run_id}",
                "execution_setup": {"pythonpath": "src", "threads": 1, "platform": platform.platform()},
                "environment": prior.environment(), "best": best, "feature_contract": artifact.feature_contract(),
                "feature_code_sha256": artifact.feature_code_hashes(), "training_code_sha256": sources,
                "thresholds": artifact.thresholds(training.threshold),
                "training_parameters": {**artifact.LR_PARAMS, "regularization": "L2"},
                "model_sha256": digest(pending / "reranker.joblib"),
                "fit_pairs_sha256": digest(pending / "fit_pairs.csv"),
                "training_summary_sha256": digest(pending / "training_summary.json"),
                "preflight": {"path": PREFLIGHT.relative_to(PROJECT_ROOT).as_posix(), "sha256": PREFLIGHT_SHA256,
                              "scope_approved": "unchanged Stage 4 cohort", "raw_mixed_components": 4,
                              "stage4_mixed_components": 0},
                "oof": provenance, "input_sha256": pinned,
            }
            prior.exp.write_json(pending / "manifest.json", manifest)
            compare_estimators(artifact.load_reranker(pending, best), model, training.matrix)
            check_hashes(pinned | sources)
            frozen_preflight()
            if destination.exists():
                raise FileExistsError(destination)
            pending.rename(destination)
        return {"status": "trained", "run_id": run_id, "fit_pairs": len(pairs),
                "threshold": training.threshold, "counts": summary["counts"]["all"],
                "archive": provenance["source"], "wall_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-id")
    modes.add_argument("--verify-run")
    args = parser.parse_args()
    run_id = args.run_id or args.verify_run
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        parser.error("Ожидалось имя каталога версии")
    print(json.dumps(run(run_id, verify=args.verify_run is not None), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
