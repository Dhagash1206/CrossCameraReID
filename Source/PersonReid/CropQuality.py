import numpy as np

from PersonReid.PipelineConfig import PipelineConfig

IDEAL_ASPECT_RATIO = 2.5  # height / width of a standing person
ASPECT_TOLERANCE = 0.4  # spread, in log space, of acceptable aspect ratios
MIN_QUALITY = 1e-3


def occlusion_ratios(boxes_xyxy: np.ndarray) -> np.ndarray:
    """For each box, the largest fraction of its area covered by any other box."""
    if len(boxes_xyxy) < 2:
        return np.zeros(len(boxes_xyxy))
    top_left = np.maximum(boxes_xyxy[:, None, :2], boxes_xyxy[None, :, :2])
    bottom_right = np.minimum(boxes_xyxy[:, None, 2:], boxes_xyxy[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    np.fill_diagonal(intersection, 0)
    areas = np.prod(boxes_xyxy[:, 2:] - boxes_xyxy[:, :2], axis=1)
    return (intersection / np.clip(areas[:, None], 1e-6, None)).max(axis=1)


def select_embeddable(boxes_xyxy: np.ndarray, confidences: np.ndarray, config: PipelineConfig) -> np.ndarray:
    """Only large, confident, unoccluded crops feed the galleries; the rest would pollute them."""
    heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    return (
        (heights >= config.min_crop_height)
        & (confidences >= config.min_embedding_confidence)
        & (occlusion_ratios(boxes_xyxy) <= config.max_occlusion_ratio)
    )


def crop_qualities(
    boxes_xyxy: np.ndarray, confidences: np.ndarray, frame_shape: tuple[int, ...], config: PipelineConfig
) -> np.ndarray:
    """Score in (0, 1] estimating how trustworthy each box's appearance embedding is.

    The product of detector confidence, resolution, visibility, completeness (not cut by the
    frame edge) and body shape. Used to weight embeddings when averaging and to rank views.
    """
    if len(boxes_xyxy) == 0:
        return np.empty((0,), dtype=np.float32)
    frame_height, frame_width = frame_shape[:2]
    widths = np.clip(boxes_xyxy[:, 2] - boxes_xyxy[:, 0], 1.0, None)
    heights = np.clip(boxes_xyxy[:, 3] - boxes_xyxy[:, 1], 1.0, None)

    resolution = np.clip(heights / config.ideal_crop_height, 0.0, 1.0)
    visibility = 1.0 - np.clip(occlusion_ratios(boxes_xyxy), 0.0, 1.0)
    margin = config.border_margin_pixels
    truncated = (
        (boxes_xyxy[:, 0] <= margin) | (boxes_xyxy[:, 1] <= margin)
        | (boxes_xyxy[:, 2] >= frame_width - margin) | (boxes_xyxy[:, 3] >= frame_height - margin)
    )
    completeness = np.where(truncated, 0.5, 1.0)
    # Boxes far from a standing person's shape are usually partial bodies or two people merged
    log_aspect_error = np.log((heights / widths) / IDEAL_ASPECT_RATIO)
    shape = np.exp(-0.5 * (log_aspect_error / ASPECT_TOLERANCE) ** 2)

    quality = confidences * resolution * visibility * completeness * shape
    return np.clip(quality, MIN_QUALITY, 1.0).astype(np.float32)
