"""Warm-up for the cross-model benchmark (experiments/cluster/README.md): encodes every
document vector set the benchmark tasks read into the embedding cache ($SILENT_RAG_CACHE),
one Slurm array task per unique encode, so the benchmark tasks only read.

Phase 1: the clean corpus, one task per unique (dataset, baseline).
Phase 2: one task per unique encode an injector makes in attach(): an F1 replacement's or
H_full_swap's documents (cache name f1_alt; the same entry for every baseline and for both
injectors), F5_index_no_normalize's (f5_nonorm), and H_mixed_truncation's (512 tokens). Each
task reads the clean state phase 1 cached and calls the injector's own attach(), so the
cache keys are exactly the ones the benchmark run looks up. Injectors that encode only
questions (F5_query_cls_pooling, H_query_no_normalize) and H_query_topic_shift cache
nothing, so they have no task.

Encoding only: no windows, no nDCG, no detector scores. Datasets are loaded with data.load
directly, which skips run.py's held-out guard for SciFact/FiQA (README, extension rule).

    python experiments/cluster/warmup.py --count 1 [--only nfc_mqa_l6]
    python experiments/cluster/warmup.py --list 2
    python experiments/cluster/warmup.py --phase 2 --task 3 [--only nfc_mqa_l6]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEV_DIR = ROOT / "experiments" / "cluster" / "configs"
EXT_DIR = ROOT / "configs" / "cluster_ext"  # SciFact/FiQA, run with --final


def config_paths(only: list[str] | None = None) -> list[Path]:
    """Every benchmark config, sorted the way run_array.sbatch globs them. `only`: config stems."""
    paths = sorted(DEV_DIR.glob("*.yaml")) + sorted(EXT_DIR.glob("*.yaml"))
    if only:
        unknown = sorted(set(only) - {p.stem for p in paths})
        if unknown:
            raise SystemExit(f"no config named {unknown}, have {[p.stem for p in paths]}")
        paths = [p for p in paths if p.stem in only]
    return paths


def is_extension(path: Path) -> bool:
    return path.resolve().is_relative_to(EXT_DIR)


def load_config(path: Path) -> dict:
    from silent_rag import run

    with open(path) as f:
        return yaml.load(f, Loader=run.UniqueKeyLoader)


def retriever_settings(cfg: dict) -> tuple:
    r = cfg.get("retriever") or {}
    return r.get("normalize", True), r.get("max_seq_length"), r.get("query_prefix", ""), r.get("chunk_size")


def tasks(phase: int, only: list[str] | None = None) -> list[tuple[Path, str, str | None]]:
    """(config, dataset, failure label or None for the clean corpus), one per unique encode,
    the first config that needs it doing it. Same order on every call."""
    from silent_rag import run

    run.load_plugins()
    out, seen = [], set()
    for path in config_paths(only):
        cfg = load_config(path)
        base = (cfg["model"], (cfg.get("retriever") or {}).get("revision"), retriever_settings(cfg))
        for dataset in (run.canonical(d) for d in cfg["datasets"]):
            if phase == 1:
                todo = [((dataset, "clean", base), None)]
            else:
                todo = []
                for label, (name, _, params) in run.failure_params(cfg["failures"]).items():
                    if name in ("F1_partial_upgrade", "H_full_swap"):
                        # like() keeps the baseline's settings and swaps in the alt model and revision
                        key = (dataset, "f1_alt", (params["alt_model"], params["alt_revision"], base[2]))
                    elif name == "F5_index_no_normalize":
                        key = (dataset, "f5_nonorm", base)
                    elif name == "H_mixed_truncation":
                        key = (dataset, "h_mixed_truncation", (base, params["max_seq_length"]))
                    else:
                        continue
                    todo.append((key, label))
            for key, label in todo:
                if key not in seen:
                    seen.add(key)
                    out.append((path, dataset, label))
    return out


def run_task(path: Path, dataset: str, label: str | None) -> None:
    from silent_rag import data, pipeline, run

    run.load_plugins()
    cfg = load_config(path)
    failures = run.failure_params(cfg["failures"])
    retriever = run.default_retriever(cfg)
    before = set(pipeline.CACHE_DIR.glob("*.npy"))
    start = time.perf_counter()
    ds = data.load(dataset)
    state = run.read_only(retriever.embed_corpus(ds))
    if label is not None:
        name, _, kwargs = failures[label]
        injector = run.INJECTORS[name](**kwargs)
        injector.qrels = ds.qrels
        injector.attach(retriever, state)
    new = sorted(p.name for p in set(pipeline.CACHE_DIR.glob("*.npy")) - before)
    print(f"{path.stem} {dataset} {label or 'clean'}: {time.perf_counter() - start:.0f} s, "
          f"new cache files {new or 'none (already cached)'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=(1, 2), help="print the number of tasks in this phase")
    parser.add_argument("--list", type=int, choices=(1, 2), help="print this phase's tasks")
    parser.add_argument("--phase", type=int, choices=(1, 2))
    parser.add_argument("--task", type=int, help="index into the phase's tasks (SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="limit to these configs (file stems)")
    args = parser.parse_args()

    if args.count:
        print(len(tasks(args.count, args.only)))
    elif args.list:
        for i, (path, dataset, label) in enumerate(tasks(args.list, args.only)):
            print(i, path.relative_to(ROOT), dataset, label or "clean")
    elif args.phase and args.task is not None:
        todo = tasks(args.phase, args.only)
        if not 0 <= args.task < len(todo):
            raise SystemExit(f"task {args.task} is out of range: phase {args.phase} has {len(todo)} tasks")
        run_task(*todo[args.task])
    else:
        parser.error("give --count N, --list N, or --phase N --task I")


if __name__ == "__main__":
    sys.exit(main())
