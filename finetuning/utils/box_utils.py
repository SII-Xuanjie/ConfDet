import numpy as np


def xywh2xwxy(boxes: np.ndarray) -> np.ndarray:

    if not isinstance(boxes, np.ndarray):
        boxes = np.array(boxes)
    boxes = boxes.copy()
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    return boxes


def resize_boxes(
    boxes: np.ndarray, new_size: tuple[int, int], original_size: tuple[int, int]
) -> np.ndarray:

    boxes = boxes.copy()
    boxes[:, 0] = boxes[:, 0] * new_size[0] / original_size[0]
    boxes[:, 1] = boxes[:, 1] * new_size[1] / original_size[1]
    boxes[:, 2] = boxes[:, 2] * new_size[0] / original_size[0]
    boxes[:, 3] = boxes[:, 3] * new_size[1] / original_size[1]
    return boxes


def normalize_boxes(boxes: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:

    boxes = boxes.copy()
    boxes[:, 0] = boxes[:, 0] / image_size[0]
    boxes[:, 1] = boxes[:, 1] / image_size[1]
    boxes[:, 2] = boxes[:, 2] / image_size[0]
    boxes[:, 3] = boxes[:, 3] / image_size[1]
    return boxes
