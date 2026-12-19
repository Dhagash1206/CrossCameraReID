import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "Source"))

from PersonReid.FeatureCache import FeatureCache, replay_association  # noqa: E402
from PersonReid.PipelineConfig import PipelineConfig  # noqa: E402
from PersonReid.ReidMetrics import IdentityBoxes, evaluate_identities, format_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a RunReid.py run against ground truth (IDF1, MOTA, purity)")
    parser.add_argument("--ground-truth", required=True,
                        help="CSV with camera_id,frame,person_id,x1,y1,x2,y2 (person_id -1 marks ignore regions)")
    parser.add_argument("--results", default="Outputs", help="Output directory of a RunReid.py run")
    parser.add_argument("--replay", action="store_true",
                        help="Re-run association from FeatureCache.npz with --config instead of reading Tracks.csv")
    parser.add_argument("--config", default="Configs/Default.yaml", help="Association settings for --replay")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU needed to match a predicted box to a true one")
    parser.add_argument("--frame-range", type=int, nargs=2, metavar=("START", "END"),
                        help="Only score frames in [START, END)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results)
    ground_truth = IdentityBoxes.from_csv(args.ground_truth, "person_id")
    if args.replay:
        config = PipelineConfig.from_yaml(args.config) if Path(args.config).exists() else PipelineConfig()
        cache = FeatureCache.load(results_dir / "FeatureCache.npz")
        replay = replay_association(cache, config)
        predictions = {
            "online": cache.identity_boxes(replay.online_ids),
            "final": cache.identity_boxes(replay.final_ids),
        }
        source = f"replay of {results_dir / 'FeatureCache.npz'} with {args.config}"
    else:
        tracks_path = results_dir / "Tracks.csv"
        predictions = {
            "online": IdentityBoxes.from_csv(tracks_path, "online_global_id"),
            "final": IdentityBoxes.from_csv(tracks_path, "global_id"),
        }
        source = str(tracks_path)

    frame_range = tuple(args.frame_range) if args.frame_range else None
    reports = {name: evaluate_identities(ground_truth, boxes, args.iou, frame_range) for name, boxes in predictions.items()}
    print(f"Evaluated {source}")
    print("\nOnline (IDs as shown live):")
    print(format_report(reports["online"]))
    print("\nFinal (after merges and global refinement, as written to Tracks.csv):")
    print(format_report(reports["final"]))
    output_file = results_dir / ("EvaluationReplay.json" if args.replay else "Evaluation.json")
    output_file.write_text(json.dumps(reports, indent=2))
    print(f"\nWrote {output_file}")


if __name__ == "__main__":
    main()
