"""Multi-camera identity metrics: IDF1 (Ristani et al. 2016), CLEAR-MOT counts, purity and agreement.

Ground truth and predictions are boxes labelled with a person identity per (camera, frame).
Boxes are matched per camera frame by IoU (Hungarian); identity metrics then ask whether
matched boxes carry consistent IDs across all frames and cameras.
"""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

IGNORE_IDENTITY = -1


@dataclass
class IdentityBoxes:
    camera_ids: np.ndarray  # (N,)
    frames: np.ndarray  # (N,)
    identities: np.ndarray  # (N,)
    boxes_xyxy: np.ndarray  # (N, 4)

    def __len__(self) -> int:
        return len(self.identities)

    def subset(self, mask: np.ndarray) -> "IdentityBoxes":
        return IdentityBoxes(self.camera_ids[mask], self.frames[mask], self.identities[mask], self.boxes_xyxy[mask])

    @classmethod
    def from_csv(cls, path: str | Path, identity_column: str) -> "IdentityBoxes":
        """Rows without an identity (pending tracks) are skipped."""
        camera_ids, frames, identities, boxes = [], [], [], []
        with open(path, newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                if row[identity_column] in ("", "None"):
                    continue
                camera_ids.append(int(row["camera_id"]))
                frames.append(int(row["frame"]))
                identities.append(int(row[identity_column]))
                boxes.append([float(row[name]) for name in ("x1", "y1", "x2", "y2")])
        return cls(
            np.asarray(camera_ids, np.int64), np.asarray(frames, np.int64),
            np.asarray(identities, np.int64), np.asarray(boxes, np.float64).reshape(-1, 4),
        )


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    first_area = np.prod(first[:, 2:] - first[:, :2], axis=1)
    second_area = np.prod(second[:, 2:] - second[:, :2], axis=1)
    return intersection / np.clip(first_area[:, None] + second_area[None, :] - intersection, 1e-9, None)


def _rows_by_camera_frame(boxes: IdentityBoxes) -> dict[tuple[int, int], np.ndarray]:
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row, key in enumerate(zip(boxes.camera_ids.tolist(), boxes.frames.tolist())):
        groups[key].append(row)
    return {key: np.asarray(rows) for key, rows in groups.items()}


def _match_boxes(ground_truth: IdentityBoxes, predictions: IdentityBoxes, iou_threshold: float) -> np.ndarray:
    """(M, 2) matched (ground_truth_row, prediction_row) pairs."""
    truth_groups = _rows_by_camera_frame(ground_truth)
    prediction_groups = _rows_by_camera_frame(predictions)
    pairs = []
    for key, truth_rows in truth_groups.items():
        prediction_rows = prediction_groups.get(key)
        if prediction_rows is None:
            continue
        overlaps = box_iou(ground_truth.boxes_xyxy[truth_rows], predictions.boxes_xyxy[prediction_rows])
        row_indices, column_indices = linear_sum_assignment(-overlaps)
        for row, column in zip(row_indices, column_indices):
            if overlaps[row, column] >= iou_threshold:
                pairs.append((truth_rows[row], prediction_rows[column]))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _drop_ignore_regions(
    ground_truth: IdentityBoxes, predictions: IdentityBoxes, iou_threshold: float
) -> tuple[IdentityBoxes, IdentityBoxes]:
    """Ground-truth boxes labelled IGNORE_IDENTITY (unlabelled or mixed tracks) and the predictions
    matched to them count neither as errors nor as hits, like MOTChallenge distractors."""
    ignore_rows = ground_truth.identities == IGNORE_IDENTITY
    if not ignore_rows.any():
        return ground_truth, predictions
    pairs = _match_boxes(ground_truth, predictions, iou_threshold)
    keep_predictions = np.ones(len(predictions), dtype=bool)
    keep_predictions[pairs[ignore_rows[pairs[:, 0]], 1]] = False
    return ground_truth.subset(~ignore_rows), predictions.subset(keep_predictions)


def _identity_scores(
    ground_truth: IdentityBoxes, predictions: IdentityBoxes, pairs: np.ndarray
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """IDF1, IDP, IDR plus the contingency table and its row/column labels."""
    truth_labels, truth_index = np.unique(ground_truth.identities, return_inverse=True)
    prediction_labels, prediction_index = np.unique(predictions.identities, return_inverse=True)
    contingency = np.zeros((len(truth_labels), len(prediction_labels)), dtype=np.int64)
    np.add.at(contingency, (truth_index[pairs[:, 0]], prediction_index[pairs[:, 1]]), 1)
    # The one-to-one person <-> predicted-ID mapping that agrees on the most boxes
    rows, columns = linear_sum_assignment(-contingency)
    identity_true_positives = float(contingency[rows, columns].sum())
    total = len(ground_truth) + len(predictions)
    idf1 = 2 * identity_true_positives / total if total else 1.0
    idp = identity_true_positives / len(predictions) if len(predictions) else 0.0
    idr = identity_true_positives / len(ground_truth) if len(ground_truth) else 0.0
    return idf1, idp, idr, contingency, truth_labels, prediction_labels


def evaluate_identities(
    ground_truth: IdentityBoxes,
    predictions: IdentityBoxes,
    iou_threshold: float = 0.5,
    frame_range: tuple[int, int] | None = None,
    per_camera: bool = True,
) -> dict:
    if frame_range is not None:
        start, end = frame_range
        ground_truth = ground_truth.subset((ground_truth.frames >= start) & (ground_truth.frames < end))
        predictions = predictions.subset((predictions.frames >= start) & (predictions.frames < end))
    ground_truth, predictions = _drop_ignore_regions(ground_truth, predictions, iou_threshold)
    if len(ground_truth) == 0:
        raise ValueError("Ground truth is empty for the evaluated frame range")

    pairs = _match_boxes(ground_truth, predictions, iou_threshold)
    idf1, idp, idr, contingency, truth_labels, prediction_labels = _identity_scores(ground_truth, predictions, pairs)

    # CLEAR-MOT identity switch: a person's matched predicted ID changes within one camera
    matched = sorted(zip(
        ground_truth.camera_ids[pairs[:, 0]].tolist(), ground_truth.frames[pairs[:, 0]].tolist(),
        ground_truth.identities[pairs[:, 0]].tolist(), predictions.identities[pairs[:, 1]].tolist(),
    ))
    identity_switches = 0
    last_prediction: dict[tuple[int, int], int] = {}
    # Multi-view agreement: a person visible in several cameras at once should get one ID everywhere
    predicted_ids_per_sighting: dict[tuple[int, int], set[int]] = defaultdict(set)
    cameras_per_sighting: dict[tuple[int, int], int] = defaultdict(int)
    for camera_id, frame, person_id, predicted_id in matched:
        previous = last_prediction.get((camera_id, person_id))
        if previous is not None and previous != predicted_id:
            identity_switches += 1
        last_prediction[(camera_id, person_id)] = predicted_id
        predicted_ids_per_sighting[(frame, person_id)].add(predicted_id)
        cameras_per_sighting[(frame, person_id)] += 1
    multi_view = [key for key, count in cameras_per_sighting.items() if count > 1]
    agreement = (
        sum(len(predicted_ids_per_sighting[key]) == 1 for key in multi_view) / len(multi_view) if multi_view else None
    )

    false_negatives = len(ground_truth) - len(pairs)
    false_positives = len(predictions) - len(pairs)
    matched_total = max(int(contingency.sum()), 1)
    report = {
        "idf1": round(idf1, 4),
        "idp": round(idp, 4),
        "idr": round(idr, 4),
        "mota": round(1.0 - (false_negatives + false_positives + identity_switches) / len(ground_truth), 4),
        "identity_switches": identity_switches,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "ground_truth_boxes": len(ground_truth),
        "predicted_boxes": len(predictions),
        # Share of each predicted ID's boxes that belong to its dominant person, and vice versa
        "purity": round(float(contingency.max(axis=0, initial=0).sum()) / matched_total, 4),
        "completeness": round(float(contingency.max(axis=1, initial=0).sum()) / matched_total, 4),
        "multi_view_agreement": None if agreement is None else round(agreement, 4),
        "true_people": len(truth_labels),
        "predicted_people": len(prediction_labels),
        "predicted_ids_per_person": {
            int(person): sorted(int(prediction_labels[column]) for column in np.flatnonzero(contingency[row]))
            for row, person in enumerate(truth_labels)
        },
    }
    if per_camera:
        report["per_camera_idf1"] = {
            int(camera_id): evaluate_identities(
                ground_truth.subset(ground_truth.camera_ids == camera_id),
                predictions.subset(predictions.camera_ids == camera_id),
                iou_threshold, per_camera=False,
            )["idf1"]
            for camera_id in np.unique(ground_truth.camera_ids)
        }
    return report


def format_report(report: dict) -> str:
    lines = [
        f"IDF1 {report['idf1']:.3f}  (IDP {report['idp']:.3f}, IDR {report['idr']:.3f})",
        f"MOTA {report['mota']:.3f}  ID switches {report['identity_switches']}  "
        f"FP {report['false_positives']}  FN {report['false_negatives']}",
        f"Purity {report['purity']:.3f}  Completeness {report['completeness']:.3f}  "
        f"Multi-view agreement {report['multi_view_agreement']}",
        f"People: {report['predicted_people']} predicted vs {report['true_people']} true",
    ]
    if "per_camera_idf1" in report:
        lines.append("Per-camera IDF1: " + ", ".join(
            f"camera {camera_id} {score:.3f}" for camera_id, score in report["per_camera_idf1"].items()
        ))
    lines.append("Predicted IDs per person: " + ", ".join(
        f"{person}->{ids}" for person, ids in report["predicted_ids_per_person"].items()
    ))
    return "\n".join(lines)
