"""Login-node setup for the cross-model benchmark (experiments/cluster/README.md).

Fetches every model and dataset the benchmark configs name into HF_HOME. Models are pinned
to each config's revisions; datasets come with their test and train splits, since canary
probes with training queries. Then it checks every config offline, in a subprocess with the
offline variables the compute nodes use, so a file missing from the cache fails here and not
on a compute node at 3 am.

    export HF_HOME=/scratch/$USER/silent-rag/hf
    python experiments/cluster/predownload.py           # download, then the offline check
    python experiments/cluster/predownload.py --check   # the offline check only

Loading SciFact/FiQA here only downloads and parses them; no results are computed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warmup import ROOT, config_paths, is_extension, load_config  # noqa: E402

OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
# weights for other frameworks; sentence-transformers on torch never reads them
SKIP_FILES = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*", "rust_model*"]


def models_and_datasets() -> tuple[list[tuple[str, str]], list[str]]:
    """(model, revision) pairs and dataset names every config uses, baselines and replacements."""
    from silent_rag import run

    models, datasets = {}, {}
    for path in config_paths():
        cfg = load_config(path)
        models[(cfg["model"], cfg["retriever"]["revision"])] = None
        for entry in cfg["failures"].values():
            if isinstance(entry, dict) and "alt_model" in entry:
                models[(entry["alt_model"], entry["alt_revision"])] = None
        for d in cfg["datasets"]:
            datasets[run.canonical(d)] = None
    return list(models), list(datasets)


def download() -> None:
    from huggingface_hub import snapshot_download

    from silent_rag import data

    models, datasets = models_and_datasets()
    for model, revision in models:
        print(f"model {model}@{revision}", flush=True)
        snapshot_download(model, revision=revision, ignore_patterns=SKIP_FILES)
    for name in datasets:
        for split in ("test", "train"):
            ds = data.load(name, split=split)
            print(f"dataset {name}/{split}: {len(ds.corpus)} docs, {len(ds.queries)} queries", flush=True)


def check_config(path: Path) -> None:
    """Everything run() checks before embedding, with the model checks made strict: F1's
    check_config lets a model that isn't cached through, which would fail on a compute node."""
    from silent_rag import data, run
    from silent_rag.detect.canary import Canary
    from silent_rag.inject.model_check import cached_file

    cfg = load_config(path)
    final = is_extension(path)
    names = run.check_datasets(cfg["datasets"], final)
    if run.run_seeds(cfg) != [10, 11, 12]:
        raise SystemExit(f"seeds are {run.run_seeds(cfg)}, the benchmark runs [10, 11, 12]")
    run.load_plugins()
    failures = run.failure_params(cfg["failures"])
    params = run.detector_params(cfg["detectors"])
    for name, cls in run.lookup(run.DETECTORS, params, "detector").items():
        cls(**params[name])
    retriever = run.default_retriever(cfg)
    run_cfg = run.injector_run_cfg(retriever)
    for label, (name, _, kwargs) in failures.items():
        checker = getattr(run.INJECTORS[name], "model_checker", None)
        if checker is not None:
            checker(kwargs["alt_model"], kwargs["alt_revision"], run_cfg["model"], run_cfg["revision"])
        elif "alt_model" in kwargs:
            cached_file(kwargs["alt_model"], kwargs["alt_revision"], "modules.json")
    run.check_injectors(failures, run_cfg)
    run.check_score_depth(cfg)
    run.check_detectors(params, cfg)
    run.check_final_revision(run_cfg, final)
    for name in names:
        ds = data.load(name)
        if len(ds.queries) < 2 * cfg["window_size"]:
            raise SystemExit(f"{name}: {len(ds.queries)} test queries, too few for two windows")
        for label, (injector, sevs, kwargs) in failures.items():
            run.INJECTORS[injector].check_dataset(kwargs, sevs, ds)
        if "canary" in params:
            canary = Canary(**params["canary"])
            canary.dataset = name
            canary.canaries(exclude=ds.queries)  # loads the train split


def check_models() -> None:
    from sentence_transformers import SentenceTransformer

    from silent_rag.inject.model_check import output_dimension

    for model, revision in models_and_datasets()[0]:
        vec = SentenceTransformer(model, revision=revision, device="cpu").encode(["offline check"])
        if vec.shape[1] != output_dimension(model, revision):
            raise SystemExit(f"{model}@{revision}: encodes {vec.shape[1]}-dim vectors, modules.json says otherwise")
        print(f"OK   model {model}@{revision} ({vec.shape[1]}-d)", flush=True)


def check() -> int:
    failed = 0
    for path in config_paths():
        try:
            check_config(path)
            print(f"OK   {path.relative_to(ROOT)}", flush=True)
        except (SystemExit, Exception) as e:  # report every config, not just the first bad one
            failed += 1
            print(f"FAIL {path.name}: {type(e).__name__}: {e}", flush=True)
    try:
        check_models()
    except (SystemExit, Exception) as e:
        failed += 1
        print(f"FAIL models: {type(e).__name__}: {e}", flush=True)
    print("offline check passed" if not failed else f"offline check: {failed} failure(s)")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only the offline check (run it with the offline env)")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.check:
        sys.exit(check())
    if not os.environ.get("HF_HOME"):
        raise SystemExit("set HF_HOME to the cache the compute nodes use, e.g. /scratch/$USER/silent-rag/hf")
    download()
    env = {**os.environ, **OFFLINE}
    sys.exit(subprocess.run([sys.executable, __file__, "--check"], env=env).returncode)


if __name__ == "__main__":
    main()
