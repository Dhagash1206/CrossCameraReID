from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class PipelineConfig:
    # Detection / per-camera tracking
    detector_weights: str = "Weights/yolo11n.pt"  # .pt, or an export from ExportModels.py
    tracker_config: str = "bytetrack.yaml"
    detection_confidence: float = 0.4  # boxes above this start and confirm tracks
    tracker_low_confidence: float = 0.1  # weaker boxes only extend existing tracks (ByteTrack second pass)
    inference_image_size: int = 640  # capped at the source resolution unless upscale_small_frames
    upscale_small_frames: bool = False  # upscaling adds compute but no detail
    frame_stride: int = 1
    half_precision: bool = False  # FP16 detection and embedding, CUDA only
    prefetch_frames: int = 8  # frames each camera's reader thread decodes ahead

    # Appearance embeddings
    reid_weights: str = "Weights/osnet_x0_25_msmt17.pt"  # .pt, .onnx or a Core ML export
    flip_augmentation: bool = True
    min_crop_height: int = 64  # tiny crops produce unreliable embeddings
    min_embedding_confidence: float = 0.5
    max_occlusion_ratio: float = 0.3
    ideal_crop_height: int = 256  # crops at least this tall get full resolution quality
    border_margin_pixels: int = 4  # boxes touching the frame edge show a truncated person

    # Cross-camera identity association
    min_track_hits_before_match: int = 8
    match_similarity_threshold: float = 0.62
    top_k_similarities: int = 3
    local_track_embedding_buffer: int = 30
    global_gallery_size: int = 100
    gallery_update_interval: int = 5
    sparse_embedding: bool = True  # tracks already linked are embedded only when their gallery updates
    gallery_outlier_similarity: float = 0.3  # views this unlike the identity are rejected
    discriminative_gallery_updates: bool = True  # galleries only learn views closest to their own identity
    local_track_ttl_frames: int = 60
    separation_max_overlap: float = 0.5  # boxes overlapping more (of the smaller box) may be one person
    cannot_link_min_frames: int = 3  # frames two IDs must be seen clearly apart to never be merged
    ambiguity_margin: float = 0.04  # defer a link while two identities score within this margin
    max_deferral_frames: int = 15
    switch_similarity_threshold: float = 0.8  # cut a track when consecutive view windows are less alike (0 = off)
    switch_window_embeddings: int = 4

    # Identity consolidation (merging fragmented IDs)
    merge_interval_frames: int = 100
    merge_similarity_threshold: float = 0.75  # cosine between identity prototypes
    consolidation_reranking: bool = True
    rerank_merge_threshold: float = 0.45  # re-ranked similarity, used when consolidation_reranking is on
    consolidation_samples_per_identity: int = 20
    reranking_k1: int = 20
    reranking_k2: int = 6
    reranking_lambda: float = 0.3

    # Global refinement: re-cluster all track segments after the run (reports use refined IDs)
    global_refinement: bool = True
    refinement_similarity_threshold: float = 0.6  # 0.4-0.65 gave equal IDF1 and fewest spurious IDs on EPFL
    refinement_min_embeddings: int = 5  # shorter segments join the nearest compatible cluster afterwards
    refinement_conflict_tolerance: float = 0.02  # frames apart allowed per frame of the smaller cluster

    # Camera topology: learned transit times between cameras
    topology_min_transitions: int = 5
    topology_weight: float = 0.05

    # Floor plan / spatial gating (enabled when a calibration file is given)
    floor_calibration: str | None = None
    spatial_gate_meters: float = 1.5  # hard cap on distance from the predicted position
    spatial_gate_chi2: float = 9.21  # 99% Mahalanobis gate for 2-D positions
    spatial_time_window_frames: int = 25
    spatial_bonus: float = 0.1
    motion_measurement_noise_m: float = 0.3
    motion_acceleration_noise: float = 0.01  # metres per frame squared
    trail_length: int = 50

    # Analytics
    segment_gap_seconds: float = 1.0

    device: str = "auto"
    cache_clear_interval_frames: int = 100

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        import yaml

        with open(path) as config_file:
            values = yaml.safe_load(config_file) or {}
        unknown_keys = set(values) - {field.name for field in fields(cls)}
        if unknown_keys:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown_keys)}")
        return cls(**values)
