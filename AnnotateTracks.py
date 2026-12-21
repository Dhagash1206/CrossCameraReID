"""Create identity ground truth by labelling whole tracks instead of individual boxes.

1. sheets: render every local track of a RunReid.py run as a row of sample crops and write a
   TrackLabels.csv template.
2. Fill the person_id column: the same number for the same real person in every camera,
   "x" for tracks to ignore (false detections, unrecognisable crops). For a track that switches
   between people, give frame ranges: "2:887-1100 3:1101-1349" (frames outside them are ignored).
   inspect renders chosen tracks densely, with frame numbers, to find the switch frame.
3. build: expand the labels to per-box ground truth for EvaluateReid.py and TuneAssociation.py.

Labelling a few dozen tracks takes minutes, against hours for box-by-box annotation. The ground
truth covers the pipeline's own detections, so it scores identity association, not detection.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SAMPLES_PER_TRACK = 6
TILE_HEIGHT = 128
TILE_WIDTH = 72
LABEL_WIDTH = 230
ROWS_PER_SHEET = 12
IGNORE_LABEL = "x"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sheets = commands.add_parser("sheets", help="Render track contact sheets and a TrackLabels.csv template")
    sheets.add_argument("sources", nargs="+", help="The same videos, in the same order, given to RunReid.py")
    sheets.add_argument("--results", default="Outputs", help="Output directory of the RunReid.py run")
    sheets.add_argument("--output", default="Annotations", help="Directory for Sheets/ and TrackLabels.csv")
    sheets.add_argument("--min-observations", type=int, default=1, help="Leave shorter tracks out of the sheets")

    inspect = commands.add_parser("inspect", help="Render chosen tracks densely with frame numbers")
    inspect.add_argument("sources", nargs="+")
    inspect.add_argument("--results", default="Outputs")
    inspect.add_argument("--tracks", nargs="+", required=True, help="camera:track pairs, e.g. 0:15 1:46")
    inspect.add_argument("--samples", type=int, default=16)
    inspect.add_argument("--output", default="Annotations/Inspect.jpg")

    build = commands.add_parser("build", help="Expand filled-in track labels to per-box ground truth")
    build.add_argument("--results", default="Outputs")
    build.add_argument("--labels", default="Annotations/TrackLabels.csv")
    build.add_argument("--output", default="Annotations/GroundTruth.csv")
    return parser.parse_args()


def read_tracks(results_dir: Path) -> dict[tuple[int, int], list[dict]]:
    tracks: dict[tuple[int, int], list[dict]] = defaultdict(list)
    with open(results_dir / "Tracks.csv", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            tracks[(int(row["camera_id"]), int(row["local_track_id"]))].append(row)
    return tracks


def read_needed_frames(source: str, frame_indices: set[int]) -> dict[int, np.ndarray]:
    """Decode only the requested frames in one sequential pass (seeking is unreliable in many codecs)."""
    capture = cv2.VideoCapture(source)
    frames, frame_index, last_needed = {}, 0, max(frame_indices, default=-1)
    while frame_index <= last_needed and capture.grab():
        if frame_index in frame_indices:
            success, frame = capture.retrieve()
            if success:
                frames[frame_index] = frame
        frame_index += 1
    capture.release()
    return frames


def evenly_spaced(rows: list[dict], count: int) -> list[dict]:
    return [rows[index] for index in np.linspace(0, len(rows) - 1, min(count, len(rows))).astype(int)]


def load_sample_frames(sources: list[str], samples: dict[tuple[int, int], list[dict]]) -> dict:
    needed: dict[int, set[int]] = defaultdict(set)
    for (camera_id, _), rows in samples.items():
        needed[camera_id].update(int(row["frame"]) for row in rows)
    return {camera_id: read_needed_frames(sources[camera_id], indices) for camera_id, indices in needed.items()}


def crop_tile(frame: np.ndarray, row: dict) -> np.ndarray:
    x1, y1, x2, y2 = (int(float(row[name])) for name in ("x1", "y1", "x2", "y2"))
    crop = frame[max(0, y1):max(y2, y1 + 1), max(0, x1):max(x2, x1 + 1)]
    scale = min(TILE_HEIGHT / crop.shape[0], TILE_WIDTH / crop.shape[1])
    resized = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    tile = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 40, dtype=np.uint8)
    top, left = (TILE_HEIGHT - resized.shape[0]) // 2, (TILE_WIDTH - resized.shape[1]) // 2
    tile[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return tile


def make_sheets(args: argparse.Namespace) -> None:
    results_dir, output_dir = Path(args.results), Path(args.output)
    tracks = {key: rows for key, rows in read_tracks(results_dir).items() if len(rows) >= args.min_observations}
    samples = {key: evenly_spaced(rows, SAMPLES_PER_TRACK) for key, rows in tracks.items()}
    frames = load_sample_frames(args.sources, samples)

    sheet_dir = output_dir / "Sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    label_rows, sheet_rows, sheet_number = [], [], 1
    ordered_keys = sorted(tracks)
    for position, key in enumerate(ordered_keys):
        camera_id, local_id = key
        rows = tracks[key]
        global_ids = Counter(row["global_id"] for row in rows if row["global_id"])
        predicted = global_ids.most_common(1)[0][0] if global_ids else ""
        first_frame, last_frame = int(rows[0]["frame"]), int(rows[-1]["frame"])

        label = np.full((TILE_HEIGHT, LABEL_WIDTH, 3), 25, dtype=np.uint8)
        for line_number, text in enumerate([
            f"camera {camera_id}  track {local_id}", f"frames {first_frame}-{last_frame}",
            f"{len(rows)} boxes", f"predicted ID {predicted or '-'}",
        ]):
            cv2.putText(label, text, (8, 28 + 28 * line_number), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles = [crop_tile(frames[camera_id][int(row["frame"])], row) for row in samples[key]]
        tiles += [np.full((TILE_HEIGHT, TILE_WIDTH, 3), 40, np.uint8)] * (SAMPLES_PER_TRACK - len(tiles))
        sheet_rows.append(np.hstack([label, *tiles]))

        sheet_name = f"Sheet{sheet_number:02d}.jpg"
        label_rows.append([camera_id, local_id, first_frame, last_frame, len(rows), predicted, "", sheet_name])
        if len(sheet_rows) == ROWS_PER_SHEET or position == len(ordered_keys) - 1:
            separator = np.full((2, sheet_rows[0].shape[1], 3), 90, np.uint8)
            stacked = [part for row in sheet_rows for part in (row, separator)]
            cv2.imwrite(str(sheet_dir / sheet_name), np.vstack(stacked))
            sheet_rows, sheet_number = [], sheet_number + 1

    labels_path = output_dir / "TrackLabels.csv"
    with open(labels_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["camera_id", "local_track_id", "first_frame", "last_frame", "boxes",
                         "predicted_global_id", "person_id", "sheet"])
        writer.writerows(label_rows)
    print(f"Wrote {sheet_number - 1} sheets to {sheet_dir} and {len(label_rows)} tracks to {labels_path}")
    print(f'Fill person_id (same number = same person in every camera, "{IGNORE_LABEL}" = ignore), then run build.')


def inspect_tracks(args: argparse.Namespace) -> None:
    all_tracks = read_tracks(Path(args.results))
    keys = [tuple(int(part) for part in pair.split(":")) for pair in args.tracks]
    missing = [key for key in keys if key not in all_tracks]
    if missing:
        raise SystemExit(f"Unknown camera:track pairs: {missing}")
    samples = {key: evenly_spaced(all_tracks[key], args.samples) for key in keys}
    frames = load_sample_frames(args.sources, samples)
    rows = []
    for camera_id, local_id in keys:
        tiles = []
        for row in samples[(camera_id, local_id)]:
            tile = crop_tile(frames[camera_id][int(row["frame"])], row)
            caption = np.full((18, TILE_WIDTH, 3), 25, np.uint8)
            cv2.putText(caption, row["frame"], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(np.vstack([tile, caption]))
        tiles += [np.full_like(tiles[0], 40)] * (args.samples - len(tiles))
        label = np.full((TILE_HEIGHT + 18, 110, 3), 25, np.uint8)
        cv2.putText(label, f"cam {camera_id}", (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(label, f"track {local_id}", (6, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.hstack([label, *tiles]))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, np.vstack(rows))
    print(f"Wrote {args.output}")


def parse_label(value: str) -> list[tuple[int, int, int]]:
    """'3' -> whole track is person 3; '2:100-200 3:201-400' -> frame ranges; 'x' -> ignore."""
    whole_track = (0, 1 << 62)
    if value == IGNORE_LABEL:
        return [(-1, *whole_track)]  # ReidMetrics.IGNORE_IDENTITY
    if ":" not in value:
        return [(int(value), *whole_track)]
    segments = []
    for segment in value.split():
        person, frame_range = segment.split(":")
        start, end = frame_range.split("-")
        segments.append((-1 if person == IGNORE_LABEL else int(person), int(start), int(end)))
    return segments


def build_ground_truth(args: argparse.Namespace) -> None:
    labels: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    unlabeled = 0
    with open(args.labels, newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            value = row["person_id"].strip().lower()
            key = (int(row["camera_id"]), int(row["local_track_id"]))
            if value:
                labels[key] = parse_label(value)
            else:
                unlabeled += 1

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(output_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["camera_id", "frame", "person_id", "x1", "y1", "x2", "y2"])
        for key, rows in sorted(read_tracks(Path(args.results)).items()):
            if key not in labels:
                continue
            for row in rows:
                frame = int(row["frame"])
                person = next((person for person, start, end in labels[key] if start <= frame <= end), -1)
                writer.writerow([key[0], frame, person, row["x1"], row["y1"], row["x2"], row["y2"]])
                written += 1
    people = sorted({person for segments in labels.values() for person, _, _ in segments if person >= 0})
    print(f"Wrote {written} ground-truth boxes for {len(people)} people to {output_path}")
    if unlabeled:
        print(f"Warning: {unlabeled} tracks have no person_id; their boxes count as false positives")


if __name__ == "__main__":
    arguments = parse_args()
    {"sheets": make_sheets, "inspect": inspect_tracks, "build": build_ground_truth}[arguments.command](arguments)
