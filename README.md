# CrossCameraReID

Multi-camera person re-identification: a person keeps **one global ID** while moving between cameras.

```
 Camera 0 ─┐   YOLO11 ─► ByteTrack ─► local tracks ─┐
 Camera 1 ─┼─►                                      ├─► OSNet embeddings ─► Global Identity Manager ─► global IDs
 Camera N ─┘   (one detector + tracker per camera)  │        (flip TTA,         • Hungarian matching on gallery similarity
                                                    │   occlusion filtering)    • same-camera exclusivity
                         floor homography ──────────┘                           • floor-plan spatial gating
                                                                                • cannot-link aware ID merging
```

## Features

| Area | Feature | What it does |
|---|---|---|
| Tracking | Per-camera tracking | YOLO11 + ByteTrack per camera; batched detection across cameras, threaded readers |
| Tracking | Kalman floor gating | Constant-velocity motion model on floor coordinates blocks impossible matches |
| Appearance | OSNet embeddings | MSMT17 weights, flip TTA, sparse mode (linked tracks embedded only for gallery updates) |
| Appearance | Crop quality weighting | Blur, size, confidence and occlusion scores weight each crop |
| Appearance | Diversity gallery | Keeps varied views per identity; discriminative updates reject crops closer to other people |
| Matching | Global association | Top-k gallery similarity + Hungarian assignment, same-camera exclusivity |
| Matching | Camera topology prior | Learns camera-to-camera transition times and boosts plausible handoffs |
| Matching | Ambiguity deferral | Waits a few frames when two identities score almost the same |
| Matching | Track switch splitting | Cuts a local track when its appearance suddenly changes |
| Consolidation | k-reciprocal re-ranking | Re-ranked distances for ID merging |
| Consolidation | Constrained clustering | Merges fragments, never joining two people seen together (incl. box-separation cannot-links) |
| Consolidation | Global refinement | Offline pass over all tracks after the run; rewrites Tracks.csv |
| Evaluation | Metrics | IDF1, MOTA, purity/completeness, multi-view agreement per camera |
| Evaluation | Feature replay | Re-run association from cached embeddings in ~10 s, no video decoding |
| Evaluation | Auto-tuning | Random + local search with a held-out frame range to catch overfitting |
| Deployment | Model export | ONNX, Core ML, TensorRT, OpenVINO, with a speed benchmark |
| Deployment | Async writers, profiler | Video writing off the main thread; per-stage timing |
| Extras | Floor plan, analytics, search | Bird's-eye map, dwell/handoffs, search identities by photo |

## Results (EPFL "4p", 2 cameras, 3,915 frames, Apple M5)

| Metric | Before | Now |
|---|---|---|
| IDF1 (final, after refinement) | 0.676 | **0.954** |
| IDF1 (online, live IDs) | 0.676 | 0.708 |
| MOTA (final) | - | 0.989 |
| Speed (full sequence, MPS) | 23.3 FPS | **45.0 FPS** |

Ground truth: [Benchmarks/EpflFourPeople](Benchmarks/EpflFourPeople) (25,371 boxes, 4 people, labelled per track
with `AnnotateTracks.py`). Known gap: the final run predicts 6 identities for 4 people (two small leftover clusters).

## Setup

Python 3.10–3.13.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r Requirements.txt
```

YOLO and OSNet weights download automatically into `Weights/` on first run. Apple Silicon (MPS) and CUDA are detected automatically.

## Data

Any set of time-synchronised videos works. For a quick test, download two views of the
[EPFL multi-camera pedestrian dataset](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/) "4p" sequence:

```bash
mkdir -p Dataset/EpflFourPeople
curl -L -A "Mozilla/5.0" -o Dataset/EpflFourPeople/Camera0.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c0.avi
curl -L -A "Mozilla/5.0" -o Dataset/EpflFourPeople/Camera1.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c1.avi
```

## Usage

```bash
# Run ReID across cameras (add --show for a live mosaic window)
python RunReid.py Dataset/EpflFourPeople/Camera0.avi Dataset/EpflFourPeople/Camera1.avi

# Optional: calibrate each camera to the floor, then run with spatial gating + floor map
python CalibrateFloor.py Dataset/EpflFourPeople/Camera0.avi --camera-id 0
python CalibrateFloor.py Dataset/EpflFourPeople/Camera1.avi --camera-id 1
python RunReid.py Dataset/EpflFourPeople/Camera0.avi Dataset/EpflFourPeople/Camera1.avi \
    --floor-calibration Configs/FloorCalibration.json

# Find a person from a photo
python SearchPerson.py query.jpg --results Outputs

# Evaluate against ground truth (add --save-features to RunReid.py first for --replay)
python RunReid.py Dataset/EpflFourPeople/Camera0.avi Dataset/EpflFourPeople/Camera1.avi --save-features
python EvaluateReid.py --ground-truth Benchmarks/EpflFourPeople/GroundTruth.csv --results Outputs --replay

# Tune association parameters on cached features (writes Configs/Tuned.yaml)
python TuneAssociation.py --features Outputs/FeatureCache.npz --ground-truth Benchmarks/EpflFourPeople/GroundTruth.csv

# Label your own data: sheets -> fill TrackLabels.csv -> build
python AnnotateTracks.py sheets --help

# Export models for deployment and benchmark them
python ExportModels.py --format onnx --benchmark --source Dataset/EpflFourPeople/Camera0.avi
```

All parameters live in [Configs/Default.yaml](Configs/Default.yaml); CLI flags override them.

## Outputs (`Outputs/`)

| File | Contents |
|---|---|
| `Camera{N}Reid.mp4` | Annotated video per camera, colour-coded by global ID |
| `FloorPlan.mp4` | Bird's-eye map with trails (when calibrated) |
| `Tracks.csv` | Every detection: camera, frame, local track ID, global ID, box, confidence |
| `Summary.json` | Unique people, per-camera dwell time, visibility segments, handoffs |
| `Gallery/PersonNNN.jpg` | Clearest crop of each identity |
| `IdentityIndex.npz` | Mean embedding per identity (used by `SearchPerson.py`) |
| `FeatureCache.npz` | Cached embeddings for replay and tuning (`--save-features`) |

## Project structure

```
RunReid.py              CLI: run the pipeline
SearchPerson.py         CLI: search a person by photo
CalibrateFloor.py       CLI: click floor points to build a camera homography
AnnotateTracks.py       CLI: label tracks to build ground truth
EvaluateReid.py         CLI: IDF1/MOTA evaluation, optional feature replay
TuneAssociation.py      CLI: parameter search with holdout
ExportModels.py         CLI: export + benchmark detector and ReID models
Configs/Default.yaml    Pipeline settings
Benchmarks/             Ground-truth labels
Source/PersonReid/
  ReidPipeline.py       Main loop wiring it all together
  PersonDetector.py     Batched YOLO detection
  CameraStream.py       Threaded video source + ByteTrack per camera
  OsnetEmbedder.py      OSNet embeddings (flip TTA)
  CropQuality.py        Crop quality scores
  IdentityGallery.py    Diversity gallery per identity
  IdentityManager.py    Online cross-camera association
  MotionModel.py        Kalman filter on floor coordinates
  CameraTopology.py     Camera transition-time prior
  Reranking.py          k-reciprocal re-ranking
  ConstrainedClustering.py  Cannot-link aware merging
  GlobalRefinement.py   Offline identity refinement
  FeatureCache.py       Embedding cache for replay
  ReidMetrics.py        IDF1, MOTA, purity, multi-view agreement
  FloorPlan.py          Homography projection + bird's-eye rendering
  TrackAnalytics.py     Tracks CSV, dwell/handoff summary, gallery crops
  AsyncVideoWriter.py   Background video writing
  StageProfiler.py      Per-stage timing
  Visualization.py      Box drawing and mosaic
  PipelineConfig.py     Config dataclass + YAML loader
Tests/                  Unit tests (association, matching components, evaluation)
```

## Tests

```bash
pytest
```

## Tuning tips

- **Too many IDs for one person:** lower `match_similarity_threshold` or `merge_similarity_threshold`.
- **Different people sharing an ID:** raise `match_similarity_threshold`, or add floor calibration.
- **Slow on CPU:** set `frame_stride: 2` or a smaller `inference_image_size`.
- **Better settings for your cameras:** label a run with `AnnotateTracks.py`, then run `TuneAssociation.py`.
- **Exported models:** on Apple Silicon, PyTorch on MPS was faster than ONNX/Core ML exports (M5: detector 6.7 ms vs 7.7 / 10.9 ms); exports pay off on CPU-only, NVIDIA (TensorRT) or Intel (OpenVINO) hosts.
