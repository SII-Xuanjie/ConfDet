import base64
import io
import json
import os
import re
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Union

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as coco_mask


class BaseRewardFunction(ABC):

    @abstractmethod
    def compute_reward(self, predict: str, ground_truth: str) -> float:
        pass

    @abstractmethod
    def get_reward_name(self) -> str:
        pass


class BoxIoURewardFunction(BaseRewardFunction):

    def get_reward_name(self) -> str:
        return "box_iou"

    def parse_ground_truth(self, ground_truth: str) -> Optional[Dict]:
        answer = ground_truth["answer"]


        resized_size = ground_truth["resized_image_size"]
        width, height = resized_size


        objects = {}

        for class_name, class_data in answer.items():
            if "boxes" in class_data:
                objects[class_name] = class_data["boxes"]

        return {"dims": (width, height), "objects": objects, "raw_data": answer}

    def parse_detection_output(
        self, text: str, width: int, height: int
    ) -> Optional[Dict]:
        try:
            text = text.replace("\n", "").strip()

            objects = {}
            scores = {}
            pattern = (
                r"<\|object_ref_start\|>(.*?)<\|object_ref_end\|>"
                r"<\|box_start\|>(.*?)<\|box_end\|>"
            )

            matches = re.findall(pattern, text)
            if not matches:
                return None

            for class_name, boxes_str in matches:
                class_name = class_name.strip()
                if class_name not in objects:
                    objects[class_name] = []
                    scores[class_name] = []


                if boxes_str.strip() == "None":
                    continue
                tokens = re.findall(r"<\s*([^<>]+?)\s*>", boxes_str)
                initial_box_count = len(objects[class_name])
                coords = []
                last_box_idx = None
                for tok in tokens:
                    tok = tok.strip()
                    if not tok:
                        continue

                    if tok.isdigit():
                        coords.append(int(tok))
                        if len(coords) == 4:
                            try:
                                x1, y1, x2, y2 = coords
                                coords = []


                                x1_abs = x1 / 1000.0 * width
                                y1_abs = y1 / 1000.0 * height
                                x2_abs = x2 / 1000.0 * width
                                y2_abs = y2 / 1000.0 * height


                                x1_final = min(x1_abs, x2_abs)
                                y1_final = min(y1_abs, y2_abs)
                                x2_final = max(x1_abs, x2_abs)
                                y2_final = max(y1_abs, y2_abs)


                                if x1_final < x2_final and y1_final < y2_final:
                                    objects[class_name].append(
                                        [x1_final, y1_final, x2_final, y2_final]
                                    )
                                    scores[class_name].append(None)
                                    last_box_idx = len(scores[class_name]) - 1
                                else:
                                    last_box_idx = None
                            except Exception:
                                coords = []
                                last_box_idx = None
                                continue
                    else:
                        m = re.match(r"(?i)^score[_-]?(\d+)$", tok)
                        if m and last_box_idx is not None:
                            try:
                                scores[class_name][last_box_idx] = (
                                    int(m.group(1)) / 100.0
                                )
                                last_box_idx = None
                            except Exception:
                                continue
                if len(objects[class_name]) == initial_box_count:
                    return None

            return {"objects": objects, "scores": scores}
        except Exception:
            return None

    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:

        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])

        inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)

        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union_area = box1_area + box2_area - inter_area

        if union_area == 0:
            return 0.0

        return inter_area / union_area

    def compute_reward(self, predict: str, ground_truth: str) -> float:

        gt_data = self.parse_ground_truth(ground_truth)
        if gt_data is None:
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"------------- Reward: {ground_truth['reward_name']}: 1.0 | Dataset: {ground_truth['dataset_name']} -------------\n\n"
                    )
                    f.write(f"Fail to parse ground truth: {ground_truth}\n")
                    f.write(f"Prediction: {predict}\n\n")
            return 0.0

        width, height = gt_data["dims"]


        pred_data = self.parse_detection_output(predict, width, height)
        if pred_data is None:
            return 0.0

        gt_objects = gt_data["objects"]
        pred_objects = pred_data["objects"]
        pred_scores = pred_data.get("scores", {})


        all_gt_boxes = [
            (box, class_name)
            for class_name, boxes in gt_objects.items()
            for box in boxes
        ]
        all_pred_boxes = [
            (box, class_name)
            for class_name, boxes in pred_objects.items()
            for box in boxes
        ]

        num_gt = len(all_gt_boxes)
        num_pred = len(all_pred_boxes)

        default_score = float(os.getenv("CONFDET_DEFAULT_SCORE", "0.5"))
        lambda_calib = float(os.getenv("CONFDET_SEP_LAMBDA", "0.2"))
        lambda_det = 1.0

        if num_gt == 0 and num_pred == 0:
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"------------- Reward: {ground_truth['reward_name']}: 1.0 | Dataset: {ground_truth['dataset_name']} -------------\n\n"
                    )
                    f.write(f"Full Rejection and pred is None. GT: {ground_truth}\n")
                    f.write(f"Prediction: {predict}\n\n")
            reward_det = 1.0
            reward_calib = 0.0
            return lambda_det * reward_det + lambda_calib * reward_calib, reward_det, reward_calib

        if num_gt == 0 and num_pred != 0:
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"------------- Reward: {ground_truth['reward_name']}: 1.0 | Dataset: {ground_truth['dataset_name']} -------------\n\n"
                    )
                    f.write(
                        f"Full Rejection and pred is not None. GT: {ground_truth}\n"
                    )
                    f.write(f"Prediction: {predict}\n\n")

            terms = []
            for cls, boxes in pred_objects.items():
                sc_list = pred_scores.get(cls, [])
                if len(sc_list) < len(boxes):
                    sc_list = list(sc_list) + [None] * (len(boxes) - len(sc_list))
                for sc in sc_list[: len(boxes)]:
                    p = default_score if sc is None else float(sc)
                    p = max(0.0, min(1.0, p))
                    terms.append(1.0 - p)

            reward_det = 0.0
            reward_calib = (sum(terms) / len(terms)) if terms else 0.0
            return lambda_det * reward_det + lambda_calib * reward_calib, reward_det, reward_calib

        total_recall_score = 0.0
        for gt_box, gt_class in all_gt_boxes:
            best_iou = 0.0
            for pred_box, pred_class in all_pred_boxes:
                if gt_class == pred_class:
                    iou = self.calculate_iou(gt_box, pred_box)
                    best_iou = max(best_iou, iou)
            total_recall_score += best_iou

        recall = total_recall_score / num_gt if num_gt > 0 else 0.0


        total_precision_score = 0.0
        for pred_box, pred_class in all_pred_boxes:
            best_iou = 0.0
            for gt_box, gt_class in all_gt_boxes:
                if pred_class == gt_class:
                    iou = self.calculate_iou(pred_box, gt_box)
                    best_iou = max(best_iou, iou)
            total_precision_score += best_iou

        precision = total_precision_score / num_pred if num_pred > 0 else 0.0


        if precision + recall == 0:
            f1_score = 0.0
        else:
            f1_score = 2 * (precision * recall) / (precision + recall)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"------------- Reward: {ground_truth['reward_name']}: {f1_score} | Dataset: {ground_truth['dataset_name']} -------------\n\n"
                )
                f.write(f"Precision: {precision}, Recall: {recall}\n\n")
                f.write(f"Prediction: {predict}\n")
                f.write(f"GT: {json.dumps(ground_truth['answer'])}\n")

        is_tp = {cls: [False] * len(preds) for cls, preds in pred_objects.items()}
        matched_gt = {
            cls: [False] * len(gt_boxes) for cls, gt_boxes in gt_objects.items()
        }
        iou_thr = float(os.getenv("CONFDET_IOU_THRESHOLD", "0.5"))

        all_classes = set(gt_objects.keys()) | set(pred_objects.keys())
        for cls in all_classes:
            gt_boxes = gt_objects.get(cls, [])
            preds = pred_objects.get(cls, [])
            if not gt_boxes or not preds:
                continue

            n_gt, n_pred = len(gt_boxes), len(preds)
            ious = [
                [self.calculate_iou(preds[j], gt_boxes[i]) for j in range(n_pred)]
                for i in range(n_gt)
            ]

            matched_gt_cls = matched_gt.setdefault(cls, [False] * n_gt)
            is_tp_cls = is_tp.setdefault(cls, [False] * n_pred)


            while True:
                best_iou = 0.0
                best_pair = None
                for gi in range(n_gt):
                    if matched_gt_cls[gi]:
                        continue
                    for pj in range(n_pred):
                        if is_tp_cls[pj]:
                            continue
                        iou = ious[gi][pj]
                        if iou > best_iou:
                            best_iou = iou
                            best_pair = (gi, pj)
                if best_pair is None or best_iou < iou_thr:
                    break
                gi, pj = best_pair
                matched_gt_cls[gi] = True
                is_tp_cls[pj] = True

        terms = []
        for cls, boxes in pred_objects.items():
            tp_flags = is_tp.get(cls, [False] * len(boxes))
            sc_list = pred_scores.get(cls, [])
            if len(sc_list) < len(boxes):
                sc_list = list(sc_list) + [None] * (len(boxes) - len(sc_list))
            for is_true, sc in zip(tp_flags[: len(boxes)], sc_list[: len(boxes)]):
                p = default_score if sc is None else float(sc)
                p = max(0.0, min(1.0, p))
                terms.append(p if is_true else (1.0 - p))

        reward_calib = (sum(terms) / len(terms)) if terms else 0.0


        visualize_path = os.getenv("LOG_VISUALIZE_PATH")
        if visualize_path:
            try:
                current_time = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                dataset_name = ground_truth.get("dataset_name", "unknown")
                save_path = (
                    f"{visualize_path}/box_iou_{dataset_name}_{current_time}.png"
                )

                if ensure_dir_exists(save_path):
                    create_visualization(
                        gt_data=gt_data,
                        pred_data=pred_data,
                        reward_score=f1_score,
                        reward_name="box_iou",
                        dataset_name=dataset_name,
                        save_path=save_path,
                    )
            except Exception as e:
                print(f"Visualization failed for box_iou: {e}")

        reward_det = f1_score
        reward = lambda_det * reward_det + lambda_calib * reward_calib
        return reward, reward_det, reward_calib


class RewardFunctionFactory:

    _reward_functions = {}

    @classmethod
    def register(cls, reward_name: str, reward_class: type):
        cls._reward_functions[reward_name] = reward_class

    @classmethod
    def get_reward_function(cls, reward_name: str) -> Optional[BaseRewardFunction]:
        if reward_name in cls._reward_functions:
            return cls._reward_functions[reward_name]()
        return None

    @classmethod
    def get_available_rewards(cls) -> List[str]:
        return list(cls._reward_functions.keys())


RewardFunctionFactory.register("box_iou", BoxIoURewardFunction)


def compute_score(
    predicts: List[str], ground_truths: List[str]
) -> List[Dict[str, float]]:
    scores = []
    for predict, ground_truth in zip(predicts, ground_truths):

        predict = re.sub(r"\s*(<|>|/)\s*", r"\1", predict)

        reward_name = ground_truth["reward_name"]

        reward_func = RewardFunctionFactory.get_reward_function(reward_name)
        if reward_func is None:
            print(f"Warning: Unknown reward function '{reward_name}', using default")
            reward_func = RewardFunctionFactory.get_reward_function("box_iou")

        accuracy_score = reward_func.compute_reward(predict, ground_truth)
        if isinstance(accuracy_score, tuple):
            overall, det, calib = accuracy_score
        else:
            overall, det, calib = accuracy_score, None, None
        entry = {"overall": overall, f"{reward_name}": overall}
        if det is not None:
            entry["reward_det"] = det
        if calib is not None:
            entry["reward_calib"] = calib
        scores.append(entry)

    return scores


def accuracy_reward(predict: str, ground_truth: str) -> float:
    reward_func = RewardFunctionFactory.get_reward_function("box_iou")
    score = reward_func.compute_reward(predict, ground_truth)
    return score[0] if isinstance(score, tuple) else score


def ensure_dir_exists(path: str) -> bool:
    try:
        directory = os.path.dirname(path)
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        return True
    except Exception as e:
        print(f"Failed to create directory: {e}")
        return False


def create_visualization(
    gt_data: Dict,
    pred_data: Dict,
    reward_score: float,
    reward_name: str,
    dataset_name: str,
    image_data: Optional[str] = None,
    save_path: Optional[str] = None,
) -> None:

    try:

        width, height = gt_data.get("dims", (1000, 1000))


        fig, (ax_gt, ax_pred) = plt.subplots(1, 2, figsize=(20, 10))


        if image_data:
            try:

                img_bytes = base64.b64decode(image_data)
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                img = img.resize((width, height))

                ax_gt.imshow(img)
                ax_pred.imshow(img)
            except Exception as e:
                print(f"Failed to decode image: {e}")

                ax_gt.set_xlim(0, width)
                ax_gt.set_ylim(height, 0)
                ax_pred.set_xlim(0, width)
                ax_pred.set_ylim(height, 0)
        else:

            ax_gt.set_xlim(0, width)
            ax_gt.set_ylim(height, 0)
            ax_pred.set_xlim(0, width)
            ax_pred.set_ylim(height, 0)


        ax_gt.set_title(f"Ground Truth\n{dataset_name}", fontsize=14, fontweight="bold")
        ax_pred.set_title(
            f"Prediction (Reward: {reward_score:.3f})\n{reward_name}",
            fontsize=14,
            fontweight="bold",
        )


        if reward_name == "box_iou":
            _visualize_box_iou(ax_gt, ax_pred, gt_data, pred_data)
        elif reward_name == "point_in_box":
            _visualize_point_in_box(ax_gt, ax_pred, gt_data, pred_data)
        elif reward_name == "point_in_mask":
            _visualize_point_in_mask(ax_gt, ax_pred, gt_data, pred_data, width, height)
        elif reward_name == "rejection":
            _visualize_rejection(ax_gt, ax_pred, gt_data, pred_data)

        ax_gt.axis("off")
        ax_pred.axis("off")
        plt.tight_layout()


        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
            plt.close()
        else:
            plt.show()

    except Exception as e:
        print(f"Visualization failed: {e}")
        if "fig" in locals():
            plt.close(fig)


def _visualize_box_iou(ax_gt, ax_pred, gt_data, pred_data):

    gt_objects = gt_data.get("objects", {})
    pred_objects = pred_data.get("objects", {})

    all_categories = set(gt_objects.keys()) | set(pred_objects.keys())
    colors = plt.cm.tab20(range(len(all_categories)))
    category_to_color = {cat: colors[i] for i, cat in enumerate(all_categories)}


    for category, boxes in gt_objects.items():
        color = category_to_color[category]
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            rect = patches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                linewidth=3,
                edgecolor=color,
                facecolor=color,
                alpha=0.3,
            )
            ax_gt.add_patch(rect)


            label = f"{category}_{i+1}" if len(boxes) > 1 else category
            ax_gt.text(
                x0,
                y0 - 10,
                label,
                fontsize=10,
                color="white",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
            )


    for category, boxes in pred_objects.items():
        color = category_to_color[category]
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            rect = patches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                linewidth=3,
                edgecolor=color,
                facecolor=color,
                alpha=0.3,
            )
            ax_pred.add_patch(rect)


            label = f"{category}_{i+1}" if len(boxes) > 1 else category
            ax_pred.text(
                x0,
                y0 - 10,
                label,
                fontsize=10,
                color="white",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
            )


def _visualize_point_in_box(ax_gt, ax_pred, gt_data, pred_data):

    gt_objects = gt_data.get("objects", {})
    pred_objects = pred_data.get("objects", {})

    all_categories = set(gt_objects.keys()) | set(pred_objects.keys())
    colors = plt.cm.tab20(range(len(all_categories)))
    category_to_color = {cat: colors[i] for i, cat in enumerate(all_categories)}


    for category, obj_data in gt_objects.items():
        color = category_to_color[category]
        boxes = obj_data.get("boxes", [])
        points = obj_data.get("points", [])


        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            rect = patches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                linewidth=3,
                edgecolor=color,
                facecolor="none",
                alpha=0.8,
            )
            ax_gt.add_patch(rect)


        for i, point in enumerate(points):
            x, y = point
            circle = patches.Circle(
                (x, y),
                radius=8,
                linewidth=3,
                edgecolor="white",
                facecolor=color,
                alpha=0.8,
            )
            ax_gt.add_patch(circle)


        if boxes and points:
            label = f"{category} (GT)"
            ax_gt.text(
                boxes[0][0],
                boxes[0][1] - 15,
                label,
                fontsize=10,
                color="white",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
            )


    for category, points in pred_objects.items():
        color = category_to_color[category]
        for i, point in enumerate(points):
            x, y = point
            circle = patches.Circle(
                (x, y),
                radius=8,
                linewidth=3,
                edgecolor="yellow",
                facecolor=color,
                alpha=0.8,
            )
            ax_pred.add_patch(circle)


            label = f"{category}_pred_{i+1}" if len(points) > 1 else f"{category}_pred"
            ax_pred.text(
                x + 15,
                y,
                label,
                fontsize=10,
                color="white",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
            )


def _visualize_point_in_mask(ax_gt, ax_pred, gt_data, pred_data, width, height):
    gt_objects = gt_data.get("objects", {})
    pred_objects = pred_data.get("objects", {})

    all_categories = set(gt_objects.keys()) | set(pred_objects.keys())
    colors = plt.cm.tab20(range(len(all_categories)))
    category_to_color = {cat: colors[i] for i, cat in enumerate(all_categories)}


    for category, obj_data in gt_objects.items():
        color = category_to_color[category]
        boxes = obj_data.get("boxes", [])
        masks = obj_data.get("masks", [])
        points = obj_data.get("points", [])


        for box in boxes:
            x0, y0, x1, y1 = box
            rect = patches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                linewidth=3,
                edgecolor=color,
                facecolor="none",
                alpha=0.8,
            )
            ax_gt.add_patch(rect)


        for mask in masks:
            try:
                if isinstance(mask, dict) and "counts" in mask:
                    binary_mask = coco_mask.decode(mask)
                elif isinstance(mask, list):
                    binary_mask = np.array(mask)
                else:
                    continue


                contours = _get_mask_contours(binary_mask)
                for contour in contours:
                    polygon = patches.Polygon(
                        contour,
                        closed=True,
                        linewidth=2,
                        edgecolor=color,
                        facecolor=color,
                        alpha=0.3,
                    )
                    ax_gt.add_patch(polygon)
            except Exception as e:
                print(f"Failed to visualize mask: {e}")


        for point in points:
            x, y = point
            circle = patches.Circle(
                (x, y),
                radius=8,
                linewidth=3,
                edgecolor="white",
                facecolor=color,
                alpha=0.8,
            )
            ax_gt.add_patch(circle)


    for category, points in pred_objects.items():
        color = category_to_color[category]
        for i, point in enumerate(points):
            x, y = point
            circle = patches.Circle(
                (x, y),
                radius=8,
                linewidth=3,
                edgecolor="yellow",
                facecolor=color,
                alpha=0.8,
            )
            ax_pred.add_patch(circle)


            label = f"{category}_pred_{i+1}" if len(points) > 1 else f"{category}_pred"
            ax_pred.text(
                x + 15,
                y,
                label,
                fontsize=10,
                color="white",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
            )


def _visualize_rejection(ax_gt, ax_pred, gt_data, pred_data):

    ax_gt.text(
        0.5,
        0.5,
        "Should be EMPTY\n(No objects)",
        transform=ax_gt.transAxes,
        ha="center",
        va="center",
        fontsize=16,
        color="green",
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8),
    )


    pred_objects = pred_data.get("objects", {})
    total_predictions = sum(len(coords) for coords in pred_objects.values())

    if total_predictions == 0:

        ax_pred.text(
            0.5,
            0.5,
            "CORRECT REJECTION\n(No predictions)",
            transform=ax_pred.transAxes,
            ha="center",
            va="center",
            fontsize=16,
            color="green",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8),
        )
    else:

        ax_pred.text(
            0.5,
            0.5,
            f"HALLUCINATION\n({total_predictions} predictions)",
            transform=ax_pred.transAxes,
            ha="center",
            va="center",
            fontsize=16,
            color="red",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightcoral", alpha=0.8),
        )


        colors = plt.cm.tab20(range(len(pred_objects)))
        color_idx = 0
        for category, coords_list in pred_objects.items():
            color = colors[color_idx % len(colors)]
            color_idx += 1

            for i, coords in enumerate(coords_list):
                if len(coords) == 4:
                    x0, y0, x1, y1 = coords
                    rect = patches.Rectangle(
                        (x0, y0),
                        x1 - x0,
                        y1 - y0,
                        linewidth=3,
                        edgecolor=color,
                        facecolor=color,
                        alpha=0.3,
                    )
                    ax_pred.add_patch(rect)
                elif len(coords) == 2:
                    x, y = coords
                    circle = patches.Circle(
                        (x, y),
                        radius=8,
                        linewidth=3,
                        edgecolor="red",
                        facecolor=color,
                        alpha=0.8,
                    )
                    ax_pred.add_patch(circle)


def _get_mask_contours(binary_mask):
    try:
        import cv2

        contours, _ = cv2.findContours(
            binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        result = []
        for contour in contours:
            if len(contour) > 2:
                points = contour.reshape(-1, 2)
                result.append(points)
        return result
    except ImportError:

        y_coords, x_coords = np.where(binary_mask)
        if len(y_coords) > 0:
            min_x, max_x = np.min(x_coords), np.max(x_coords)
            min_y, max_y = np.min(y_coords), np.max(y_coords)
            return [
                np.array(
                    [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]]
                )
            ]
        return []
