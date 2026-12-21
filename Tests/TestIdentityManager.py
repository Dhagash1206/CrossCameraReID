import numpy as np
import pytest

from PersonReid.IdentityManager import GlobalIdentityManager
from PersonReid.OsnetEmbedder import l2_normalize
from PersonReid.PipelineConfig import PipelineConfig

EMBEDDING_SIZE = 512


@pytest.fixture
def random_generator():
    return np.random.default_rng(seed=7)


def make_person(random_generator) -> np.ndarray:
    return l2_normalize(random_generator.normal(size=EMBEDDING_SIZE))


def noisy_view(person: np.ndarray, random_generator) -> np.ndarray:
    return l2_normalize(person + random_generator.normal(scale=0.02, size=EMBEDDING_SIZE))


def feed(manager, random_generator, camera_id, frames, people_by_local_id, positions=None):
    """Feed several frames of one camera; returns the last {local_id: global_id} mapping."""
    mapping = {}
    local_ids = np.array(list(people_by_local_id), dtype=np.int64)
    for frame_index in frames:
        embeddings = [noisy_view(person, random_generator) for person in people_by_local_id.values()]
        mapping = manager.update(camera_id, frame_index, local_ids, embeddings, positions)
    return mapping


def test_same_person_in_two_cameras_shares_global_id(random_generator):
    manager = GlobalIdentityManager(PipelineConfig())
    person = make_person(random_generator)
    first = feed(manager, random_generator, camera_id=0, frames=range(10), people_by_local_id={1: person})
    second = feed(manager, random_generator, camera_id=1, frames=range(10), people_by_local_id={4: person})
    assert first[1] == second[4] == 1


def test_different_people_get_different_ids(random_generator):
    manager = GlobalIdentityManager(PipelineConfig())
    first = feed(manager, random_generator, 0, range(10), {1: make_person(random_generator)})
    second = feed(manager, random_generator, 1, range(10), {1: make_person(random_generator)})
    assert first[1] != second[1]


def test_simultaneous_tracks_in_one_camera_never_share_id(random_generator):
    manager = GlobalIdentityManager(PipelineConfig())
    person = make_person(random_generator)
    mapping = feed(manager, random_generator, 0, range(10), {1: person, 2: person})
    assert mapping[1] != mapping[2]


def test_spatial_gate_blocks_lookalikes_far_apart(random_generator):
    manager = GlobalIdentityManager(PipelineConfig(spatial_gate_meters=1.5))
    person = make_person(random_generator)
    first = feed(manager, random_generator, 0, range(10), {1: person}, positions=np.array([[0.0, 0.0]]))
    second = feed(manager, random_generator, 1, range(10), {1: person}, positions=np.array([[8.0, 8.0]]))
    assert first[1] != second[1]


def test_spatial_gate_allows_nearby_match(random_generator):
    manager = GlobalIdentityManager(PipelineConfig(spatial_gate_meters=1.5))
    person = make_person(random_generator)
    first = feed(manager, random_generator, 0, range(10), {1: person}, positions=np.array([[2.0, 2.0]]))
    second = feed(manager, random_generator, 1, range(10), {1: person}, positions=np.array([[2.3, 2.1]]))
    assert first[1] == second[1]


def test_consolidation_merges_fragmented_identity(random_generator):
    # An impossible match threshold forces fragmentation that consolidation must repair
    manager = GlobalIdentityManager(PipelineConfig(match_similarity_threshold=2.0))
    person = make_person(random_generator)
    feed(manager, random_generator, 0, range(10), {1: person})
    feed(manager, random_generator, 1, range(10), {1: person})
    assert len(manager.identities) == 2

    assert manager.consolidate() == [(2, 1)]
    assert manager.resolve(2) == 1
    assert manager.local_tracks[(1, 1)].global_id == 1


def test_cannot_link_prevents_merging_coexisting_people(random_generator):
    manager = GlobalIdentityManager(PipelineConfig(match_similarity_threshold=2.0))
    person = make_person(random_generator)
    feed(manager, random_generator, 0, range(10), {1: person, 2: person})
    assert manager.consolidate() == []
    assert len(manager.identities) == 2


def test_moving_person_is_handed_off_at_the_predicted_position(random_generator):
    # Walks 0.1 m per frame; reappears in camera 1 1.6 m beyond the last raw sighting, which a
    # gate around the last sighting (1.5 m) would reject but the motion model predicts
    manager = GlobalIdentityManager(PipelineConfig(spatial_gate_meters=1.5))
    person = make_person(random_generator)
    for frame in range(20):
        feed(manager, random_generator, 0, [frame], {1: person}, positions=np.array([[0.1 * frame, 0.0]]))
    mapping = {}
    for frame in range(35, 45):
        mapping = feed(manager, random_generator, 1, [frame], {7: person},
                       positions=np.array([[0.1 * frame, 0.0]]))
    assert mapping[7] == 1


def test_motion_gate_blocks_a_lookalike_walking_elsewhere(random_generator):
    manager = GlobalIdentityManager(PipelineConfig())
    person = make_person(random_generator)
    for frame in range(20):
        feed(manager, random_generator, 0, [frame], {1: person}, positions=np.array([[0.1 * frame, 0.0]]))
    mapping = {}
    for frame in range(20, 30):
        mapping = feed(manager, random_generator, 1, [frame], {7: person}, positions=np.array([[-3.0, 0.0]]))
    assert mapping[7] != 1


def test_contested_link_waits_then_commits(random_generator):
    config = PipelineConfig(ambiguity_margin=0.1, max_deferral_frames=5)
    manager = GlobalIdentityManager(config)
    first = make_person(random_generator)
    second = l2_normalize(first + random_generator.normal(scale=0.05, size=EMBEDDING_SIZE))
    feed(manager, random_generator, 0, range(10), {1: first, 2: second})
    # A third camera view halfway between two identities that are both visible elsewhere
    between = l2_normalize(first + second)
    mappings = [feed(manager, random_generator, 1, [frame], {5: between}) for frame in range(10, 25)]
    first_linked_frame = next(index for index, mapping in enumerate(mappings) if mapping[5] is not None)
    assert first_linked_frame == 7 + 5  # 8 embeddings needed, then 5 deferred frames
    assert mappings[-1][5] in (1, 2)


def test_reranked_consolidation_merges_only_the_fragment(random_generator):
    config = PipelineConfig(match_similarity_threshold=2.0, consolidation_reranking=True)
    manager = GlobalIdentityManager(config)
    alice, bob = make_person(random_generator), make_person(random_generator)
    feed(manager, random_generator, 0, range(10), {1: alice})
    feed(manager, random_generator, 1, range(10), {1: bob})
    feed(manager, random_generator, 1, range(20, 30), {2: alice})
    assert len(manager.identities) == 3
    assert manager.consolidate() == [(3, 1)]


def test_linked_tracks_only_request_gallery_embeddings(random_generator):
    manager = GlobalIdentityManager(PipelineConfig(gallery_update_interval=5))
    person = make_person(random_generator)
    assert manager.wants_embedding(0, 1)  # unknown track
    feed(manager, random_generator, 0, range(10), {1: person})
    assert manager.local_tracks[(0, 1)].global_id is not None
    requested = []
    for frame in range(10, 20):
        requested.append(manager.wants_embedding(0, 1))
        feed(manager, random_generator, 0, [frame], {1: person})
    assert sum(requested) == 2  # once per gallery_update_interval frames
