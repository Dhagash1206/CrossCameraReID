"""Tune cross-camera association by replaying a feature cache against ground truth.

Each trial replays association (no detector or ReID model runs) with sampled parameters and
scores IDF1. The tuning score uses only the first part of the sequence; the held-out tail
shows whether the gain is real or overfitted.
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "Source"))

from PersonReid.FeatureCache import FeatureCache, replay_association  # noqa: E402
from PersonReid.PipelineConfig import PipelineConfig  # noqa: E402
from PersonReid.ReidMetrics import IdentityBoxes, evaluate_identities  # noqa: E402

# name -> ("uniform", low, high) or ("choice", options)
SEARCH_SPACE = {
    "match_similarity_threshold": ("uniform", 0.45, 0.80),
    "top_k_similarities": ("choice", [1, 3, 5, 10]),
    "min_track_hits_before_match": ("choice", [4, 6, 8, 12, 16]),
    "ambiguity_margin": ("uniform", 0.0, 0.10),
    "max_deferral_frames": ("choice", [5, 15, 30]),
    "gallery_outlier_similarity": ("uniform", 0.0, 0.5),
    "consolidation_reranking": ("choice", [True, False]),
    "rerank_merge_threshold": ("uniform", 0.25, 0.70),
    "merge_similarity_threshold": ("uniform", 0.60, 0.90),
    "merge_interval_frames": ("choice", [25, 50, 100, 200]),
    "topology_weight": ("choice", [0.0, 0.03, 0.05, 0.1]),
    "local_track_ttl_frames": ("choice", [30, 60, 120]),
}
LOCAL_SEARCH_SHARE = 0.3  # final share of trials spent perturbing the best configuration
LOCAL_STEP = 0.1  # perturbation size as a fraction of each uniform range

_worker: dict = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="Outputs/FeatureCache.npz", help="From RunReid.py --save-features")
    parser.add_argument("--ground-truth", required=True, help="CSV from AnnotateTracks.py build")
    parser.add_argument("--config", default="Configs/Default.yaml", help="Starting point; also trial 0")
    parser.add_argument("--trials", type=int, default=120)
    parser.add_argument("--holdout", type=float, default=0.3, help="Final fraction of frames kept out of tuning")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", default="Configs/Tuned.yaml", help="Best configuration, as a full config file")
    return parser.parse_args()


def _initialise_worker(features_path: str, ground_truth_path: str, base_config: PipelineConfig, iou: float,
                       tuning_range: tuple[int, int], holdout_range: tuple[int, int] | None) -> None:
    _worker.update(
        cache=FeatureCache.load(features_path),
        ground_truth=IdentityBoxes.from_csv(ground_truth_path, "person_id"),
        base_config=base_config, iou=iou, tuning_range=tuning_range, holdout_range=holdout_range,
    )


def run_trial(overrides: dict) -> tuple[dict, dict, dict | None]:
    config = replace(_worker["base_config"], **overrides)
    predictions = _worker["cache"].identity_boxes(replay_association(_worker["cache"], config).final_ids)
    evaluate = lambda frame_range: evaluate_identities(  # noqa: E731
        _worker["ground_truth"], predictions, _worker["iou"], frame_range, per_camera=False
    )
    holdout_range = _worker["holdout_range"]
    return overrides, evaluate(_worker["tuning_range"]), evaluate(holdout_range) if holdout_range else None


def sample_random(generator: np.random.Generator) -> dict:
    overrides = {}
    for name, (kind, *spec) in SEARCH_SPACE.items():
        if kind == "uniform":
            overrides[name] = round(float(generator.uniform(spec[0], spec[1])), 3)
        else:
            overrides[name] = spec[0][generator.integers(len(spec[0]))]
    return overrides


def sample_near(best: dict, generator: np.random.Generator) -> dict:
    """Perturb a few parameters of the best trial so far."""
    overrides = dict(best)
    for name in map(str, generator.choice(list(SEARCH_SPACE), size=int(generator.integers(1, 4)), replace=False)):
        kind, *spec = SEARCH_SPACE[name]
        if kind == "uniform":
            low, high = spec
            current = overrides.get(name, (low + high) / 2)
            overrides[name] = round(float(np.clip(current + generator.normal(0, LOCAL_STEP * (high - low)), low, high)), 3)
        else:
            overrides[name] = spec[0][generator.integers(len(spec[0]))]
    return overrides


def score_key(result: tuple[dict, dict, dict | None]) -> tuple[float, int]:
    return result[1]["idf1"], -result[1]["identity_switches"]


def write_config(path: Path, config: PipelineConfig, header: str) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(asdict(config), sort_keys=False))


def main() -> None:
    args = parse_args()
    base_config = PipelineConfig.from_yaml(args.config) if Path(args.config).exists() else PipelineConfig()
    cache = FeatureCache.load(args.features)
    first_frame, last_frame = int(cache.step_frames.min()), int(cache.step_frames.max()) + 1
    split_frame = int(first_frame + (1.0 - args.holdout) * (last_frame - first_frame))
    tuning_range = (first_frame, split_frame)
    holdout_range = (split_frame, last_frame) if args.holdout > 0 else None
    print(f"Tuning on frames {tuning_range}, holdout {holdout_range}, {args.trials} trials, {args.workers} workers")

    generator = np.random.default_rng(args.seed)
    random_trials = max(1, int(round(args.trials * (1 - LOCAL_SEARCH_SHARE))))
    initializer_arguments = (args.features, args.ground_truth, base_config, args.iou, tuning_range, holdout_range)
    with ProcessPoolExecutor(args.workers, initializer=_initialise_worker, initargs=initializer_arguments) as pool:
        # Trial 0 is the starting configuration, so every later score has a reference point
        candidates = [{}] + [sample_random(generator) for _ in range(random_trials - 1)]
        results = list(pool.map(run_trial, candidates))
        best = max(results, key=score_key)[0]
        local_candidates = [sample_near(best, generator) for _ in range(args.trials - random_trials)]
        results += list(pool.map(run_trial, local_candidates))

    ranked = sorted(results, key=score_key, reverse=True)
    baseline = results[0]
    print(f"\n{'rank':>4} {'tune IDF1':>9} {'holdout':>8} {'switches':>8} {'people':>6}  changed parameters")
    for rank, (overrides, tuning, holdout) in enumerate(ranked[:10], start=1):
        changes = ", ".join(f"{name}={value}" for name, value in overrides.items()
                            if value != getattr(base_config, name)) or "(starting config)"
        holdout_text = f"{holdout['idf1']:.3f}" if holdout else "-"
        print(f"{rank:>4} {tuning['idf1']:>9.3f} {holdout_text:>8} {tuning['identity_switches']:>8} "
              f"{tuning['predicted_people']:>6}  {changes}")

    trials_path = Path(args.features).with_name("TuningTrials.csv")
    with open(trials_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["tune_idf1", "holdout_idf1", "identity_switches", "predicted_people", *SEARCH_SPACE])
        for overrides, tuning, holdout in ranked:
            writer.writerow([tuning["idf1"], holdout["idf1"] if holdout else "", tuning["identity_switches"],
                             tuning["predicted_people"], *(overrides.get(name, "") for name in SEARCH_SPACE)])

    best_overrides, best_tuning, best_holdout = ranked[0]
    tuned_config = replace(base_config, **best_overrides)
    summary = (f"tune IDF1 {baseline[1]['idf1']:.3f} -> {best_tuning['idf1']:.3f}"
               + (f", holdout IDF1 {baseline[2]['idf1']:.3f} -> {best_holdout['idf1']:.3f}" if best_holdout else ""))
    write_config(Path(args.output), tuned_config,
                 f"# Generated by TuneAssociation.py from {args.config} ({len(results)} trials)\n# {summary}\n")
    print(f"\nStarting config vs best: {summary}")
    print(f"Wrote {args.output} and {trials_path}")


if __name__ == "__main__":
    main()
