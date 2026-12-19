import numpy as np
import pytest

from PersonReid.FeatureCache import FeatureCache, FeatureRecorder, replay_association
from PersonReid.IdentityManager import GlobalIdentityManager
from PersonReid.OsnetEmbedder import l2_normalize
from PersonReid.PipelineConfig import PipelineConfig
from PersonReid.ReidMetrics import IdentityBoxes, evaluate_identities

EMBEDDING_SIZE = 128


def boxes_for(rows: list[tuple[int, int, int]]) -> IdentityBoxes:
    """rows of (camera_id, frame, identity); each identity gets its own fixed box position."""
    camera_ids, frames, identities = (np.array(column, dtype=np.int64) for column in zip(*rows))
    left = 100.0 * np.mod(identities, 5)
    boxes = np.stack([left, np.zeros_like(left), left + 50, np.full_like(left, 120.0)], axis=1)
    return IdentityBoxes(camera_ids, frames, identities, boxes)


def relabel(boxes: IdentityBoxes, identities: np.ndarray) -> IdentityBoxes:
    return IdentityBoxes(boxes.camera_ids, boxes.frames, identities, boxes.boxes_xyxy)


def test_perfect_predictions_score_one_whatever_the_labels():
    truth = boxes_for([(0, frame, person) for frame in range(10) for person in (1, 2)])
    report = evaluate_identities(truth, relabel(truth, truth.identities + 40))
    assert report["idf1"] == 1.0 and report["mota"] == 1.0 and report["identity_switches"] == 0


def test_split_identity_halves_idf1():
    truth = boxes_for([(0, frame, 1) for frame in range(10)])
    predictions = relabel(truth, np.array([7] * 5 + [8] * 5))
    report = evaluate_identities(truth, predictions)
    assert report["idf1"] == pytest.approx(0.5)
    assert report["identity_switches"] == 1
    assert report["predicted_ids_per_person"] == {1: [7, 8]}


def test_merged_people_lower_purity():
    truth = boxes_for([(0, frame, person) for frame in range(10) for person in (1, 2)])
    report = evaluate_identities(truth, relabel(truth, np.full(len(truth), 7)))
    assert report["idf1"] == pytest.approx(0.5)
    assert report["purity"] == pytest.approx(0.5)


def test_multi_view_agreement_detects_cross_camera_disagreement():
    truth = boxes_for([(camera, frame, 1) for frame in range(5) for camera in (0, 1)])
    agreeing = evaluate_identities(truth, relabel(truth, np.full(len(truth), 3)))
    disagreeing = evaluate_identities(truth, relabel(truth, np.where(truth.camera_ids == 0, 3, 4)))
    assert agreeing["multi_view_agreement"] == 1.0
    assert disagreeing["multi_view_agreement"] == 0.0


def test_ignore_regions_are_neither_hits_nor_errors():
    truth = boxes_for([(0, frame, person) for frame in range(4) for person in (1, -1)])
    predictions = relabel(truth, np.where(truth.identities == 1, 5, 9))
    report = evaluate_identities(truth, predictions)
    assert report["false_positives"] == 0
    assert report["ground_truth_boxes"] == 4 and report["idf1"] == 1.0


def test_replayed_cache_reproduces_live_association(tmp_path):
    random_generator = np.random.default_rng(seed=3)
    people = [l2_normalize(random_generator.normal(size=EMBEDDING_SIZE)) for _ in range(2)]
    config = PipelineConfig(merge_interval_frames=10)
    live_manager = GlobalIdentityManager(config)
    recorder = FeatureRecorder()
    truth_rows, live_ids = [], []
    for frame in range(30):
        for camera_id in (0, 1):
            local_ids = np.array([10 * camera_id + 1, 10 * camera_id + 2])
            embeddings = [
                l2_normalize(person + random_generator.normal(scale=0.02, size=EMBEDDING_SIZE)) for person in people
            ]
            # As in the live pipeline: everything is recorded, association gets the sparse schedule
            wanted = [live_manager.wants_embedding(camera_id, local_id) for local_id in local_ids.tolist()]
            truth_view = boxes_for([(camera_id, frame, person) for person in (1, 2)])
            qualities = np.ones(2, dtype=np.float32)
            mapping = live_manager.update(
                camera_id, frame, local_ids, [e if w else None for e, w in zip(embeddings, wanted)], None, qualities
            )
            recorder.add(camera_id, frame, local_ids, truth_view.boxes_xyxy.astype(np.float32),
                         np.ones(2), embeddings, qualities, None)
            truth_rows += [(camera_id, frame, person) for person in (1, 2)]
            live_ids += [mapping[local_id] for local_id in local_ids.tolist()]
        live_manager.finish_frame()
    recorder.save(tmp_path / "FeatureCache.npz", {0: 25.0, 1: 25.0}, frame_stride=1)

    cache = FeatureCache.load(tmp_path / "FeatureCache.npz")
    replay = replay_association(cache, config)
    assert len(replay.manager.identities) == len(live_manager.identities) == 2
    live = np.array([-1 if global_id is None else global_id for global_id in live_ids])
    assert np.array_equal(replay.online_ids, live)

    truth = boxes_for(truth_rows)
    online = evaluate_identities(truth, cache.identity_boxes(replay.online_ids))
    # Online, every shown ID is right; recall misses the 8 frames each track waits before linking
    assert online["idp"] == 1.0 and online["multi_view_agreement"] == 1.0
    assert online["idr"] == pytest.approx(23 / 30, abs=1e-3)
    # Global refinement also labels those waiting frames
    final = evaluate_identities(truth, cache.identity_boxes(replay.final_ids))
    assert final["idf1"] == 1.0
