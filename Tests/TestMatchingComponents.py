import numpy as np
import pytest

from PersonReid.CameraTopology import CameraTopology
from PersonReid.CropQuality import crop_qualities
from PersonReid.IdentityGallery import IdentityGallery
from PersonReid.MotionModel import FloorKalmanFilter
from PersonReid.OsnetEmbedder import l2_normalize
from PersonReid.PipelineConfig import PipelineConfig
from PersonReid.Reranking import k_reciprocal_distances, rerank_query_gallery

EMBEDDING_SIZE = 64


@pytest.fixture
def random_generator():
    return np.random.default_rng(seed=11)


def views_of(center: np.ndarray, count: int, noise: float, random_generator) -> np.ndarray:
    return l2_normalize(center + random_generator.normal(scale=noise, size=(count, len(center))))


# ----- k-reciprocal re-ranking -------------------------------------------------------------------

def test_reranking_separates_people(random_generator):
    first = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    second = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    features = np.concatenate([views_of(first, 10, 0.1, random_generator), views_of(second, 10, 0.1, random_generator)])
    distances = k_reciprocal_distances(features, k1=8, k2=3)
    within = np.concatenate([distances[:10, :10][~np.eye(10, dtype=bool)], distances[10:, 10:][~np.eye(10, dtype=bool)]])
    between = np.concatenate([distances[:10, 10:].ravel(), distances[10:, :10].ravel()])
    assert within.max() < between.min()


def test_reranking_demotes_a_lookalike(random_generator):
    """A distractor that is close to the query but whose neighbours are another person's views."""
    noise = 0.5 / np.sqrt(EMBEDDING_SIZE)
    person = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    other = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    query = views_of(person, 1, noise, random_generator)
    true_views = views_of(person, 6, noise, random_generator)
    lookalike = l2_normalize(0.8 * person + 0.2 * other)[None]
    other_views = views_of(l2_normalize(0.6 * person + 0.4 * other), 6, noise / 2, random_generator)
    gallery = np.concatenate([true_views, lookalike, other_views])

    cosine_rank = np.argsort(-(gallery @ query[0]))
    reranked = np.argsort(rerank_query_gallery(query, gallery, k1=6, k2=3)[0])
    assert cosine_rank[0] == 6  # plain cosine puts the lookalike first
    assert set(reranked[:6].tolist()) == set(range(6))  # re-ranking puts every true view ahead of it


def test_reranking_handles_tiny_sets(random_generator):
    assert k_reciprocal_distances(views_of(np.ones(EMBEDDING_SIZE), 1, 0.1, random_generator)).shape == (1, 1)
    assert k_reciprocal_distances(views_of(np.ones(EMBEDDING_SIZE), 2, 0.1, random_generator)).shape == (2, 2)


# ----- identity gallery ----------------------------------------------------------------------------

def test_full_gallery_evicts_duplicates_not_new_viewpoints(random_generator):
    front = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    back = l2_normalize(front + random_generator.normal(scale=0.8, size=EMBEDDING_SIZE))
    gallery = IdentityGallery(capacity=5)
    for view in views_of(front, 5, 0.01, random_generator):
        gallery.add(view)
    assert gallery.add(back)
    assert len(gallery) == 5
    assert np.isclose((gallery.views @ back).max(), 1.0, atol=1e-5)
    # Another near-duplicate frame is less useful than everything stored and is dropped
    assert not gallery.add(views_of(front, 1, 0.001, random_generator)[0], quality=0.1)


def test_gallery_rejects_outliers(random_generator):
    person = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    gallery = IdentityGallery(capacity=10, outlier_similarity=0.3)
    for view in views_of(person, 3, 0.05, random_generator):
        gallery.add(view)
    stranger = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    assert not gallery.add(stranger)
    assert gallery.add(stranger, reject_outliers=False)


def test_prototype_is_quality_weighted(random_generator):
    sharp = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    blurry = l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))
    gallery = IdentityGallery(capacity=4)
    gallery.add(sharp, quality=1.0)
    gallery.add(blurry, quality=0.01)
    assert gallery.prototype() @ sharp > 0.99


# ----- floor-plan Kalman filter --------------------------------------------------------------------

def test_kalman_learns_walking_velocity():
    walker = FloorKalmanFilter(np.array([0.0, 0.0]), 0, measurement_noise_m=0.05, acceleration_noise=0.01)
    for frame in range(1, 40):
        walker.update(np.array([0.05 * frame, 0.0]), frame)
    assert walker.velocity == pytest.approx([0.05, 0.0], abs=0.005)
    assert walker.predict_position(49) == pytest.approx([2.45, 0.0], abs=0.1)


def test_kalman_gate_accepts_consistent_and_rejects_teleport():
    walker = FloorKalmanFilter(np.array([1.0, 1.0]), 0, measurement_noise_m=0.3, acceleration_noise=0.01)
    for frame in range(1, 10):
        walker.update(np.array([1.0, 1.0]), frame)
    assert walker.gate_distance_sq(np.array([1.2, 1.1]), 10) < 9.21
    assert walker.gate_distance_sq(np.array([4.0, 4.0]), 10) > 9.21


# ----- camera topology -----------------------------------------------------------------------------

def test_topology_rewards_typical_transit_times():
    topology = CameraTopology(min_transitions=5, weight=0.05)
    assert topology.adjustment(0, 1, 50) == 0.0
    for gap in (48, 50, 52, 49, 51):
        topology.record(0, 1, gap)
    assert topology.adjustment(0, 1, 50) == pytest.approx(0.05)
    assert topology.adjustment(0, 1, 500) == pytest.approx(-0.05)
    assert topology.adjustment(1, 0, 50) == 0.0  # the reverse direction is learned separately


# ----- crop quality --------------------------------------------------------------------------------

def test_crop_quality_prefers_clear_complete_views():
    config = PipelineConfig()
    boxes = np.array([
        [100, 50, 180, 250],   # clear, standing, fully inside the frame
        [0, 50, 80, 250],      # cut by the left frame edge
        [300, 380, 330, 400],  # tiny
        [500, 50, 580, 250],   # mostly hidden behind the next box
        [505, 55, 585, 255],
    ], dtype=np.float32)
    qualities = crop_qualities(boxes, np.full(5, 0.9, np.float32), (480, 640, 3), config)
    assert qualities[0] == qualities.max()
    assert qualities[1] < qualities[0] and qualities[2] < qualities[0] and qualities[3] < qualities[0]
