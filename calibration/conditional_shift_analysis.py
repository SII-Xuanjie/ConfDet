import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_SCORE = 0.2
EPS = 1e-6
SIZE_SMALL_AREA = 32 * 32
SIZE_MEDIUM_AREA = 96 * 96


@dataclass
class PredictionSample:
    image_path: str
    pred_class: str
    score: float
    label: int
    x0: float
    y0: float
    x1: float
    y1: float
    area: float
    size_bin: str
    density_count: int
    density_bin: str
    ambiguity_score: Optional[float]
    ambiguity_bin: str


def iou_xyxy(b1: Sequence[float], b2: Sequence[float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    denom = a1 + a2 - inter
    return inter / denom if denom > 0 else 0.0


def normalize_score(score, score_norm: float, default_score: float) -> float:
    if score is None:
        return default_score
    try:
        score = float(score)
    except Exception:
        return default_score
    if not np.isfinite(score):
        return default_score
    if score_norm <= 0:
        raise ValueError("score_norm must be positive; use 100 for tokens or 1 for probabilities.")
    score = score / score_norm
    return max(0.0, min(1.0, score))


def to_lower_keys(d: Dict) -> Dict:
    return {str(k).lower().strip(): v for k, v in d.items()}


def normalize_box(bbox: Sequence[float]) -> Optional[List[float]]:
    if bbox is None or len(bbox) < 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    except Exception:
        return None
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def extract_predictions(
    pred_dict: Dict, score_norm: float, default_score: float
) -> Dict[str, List[Tuple[List[float], float]]]:
    out: Dict[str, List[Tuple[List[float], float]]] = {}
    for cls, items in pred_dict.items():
        cls_key = str(cls).lower().strip()
        out.setdefault(cls_key, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                bbox = normalize_box(item.get("bbox"))
                score = normalize_score(item.get("score"), score_norm, default_score)
            else:
                bbox = normalize_box(item)
                score = normalize_score(None, score_norm, default_score)
            if bbox is None:
                continue
            out[cls_key].append((bbox, score))
    return out


def flatten_gt(gt_dict: Dict) -> List[Tuple[str, List[float]]]:
    out = []
    for cls, boxes in to_lower_keys(gt_dict).items():
        if not isinstance(boxes, list):
            continue
        for box in boxes:
            norm = normalize_box(box)
            if norm is not None:
                out.append((cls, norm))
    return out


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stable_split(items: List[Dict], prior_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    prior = []
    eval_items = []
    for item in items:
        image_path = str(item.get("image_path") or item.get("image_name") or "")
        digest = hashlib.md5(f"{seed}:{image_path}".encode("utf-8")).hexdigest()
        frac = int(digest[:8], 16) / 0xFFFFFFFF
        if frac < prior_ratio:
            prior.append(item)
        else:
            eval_items.append(item)
    return prior, eval_items


def box_area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def get_size_bin(area: float) -> str:
    if area < SIZE_SMALL_AREA:
        return "small"
    if area < SIZE_MEDIUM_AREA:
        return "medium"
    return "large"


def parse_int_list(value: str) -> List[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def get_density_bin(count: int, thresholds: List[int]) -> str:
    if count <= 0:
        return "0"
    lo = 1
    for thr in thresholds:
        if count <= thr:
            return f"{lo}-{thr}"
        lo = thr + 1
    return f"{lo}+"


def build_prediction_samples(
    data: List[Dict],
    iou_thr: float,
    score_norm: float,
    default_score: float,
    density_thresholds: List[int],
    ambiguity_prior: Optional[Dict[str, Dict]] = None,
) -> List[PredictionSample]:
    samples: List[PredictionSample] = []
    ambiguity_prior = ambiguity_prior or {}

    for item in data:
        image_path = str(item.get("image_path") or item.get("image_name") or "")
        gt = to_lower_keys(item.get("gt", {}) or {})
        preds = extract_predictions(
            item.get("extracted_predictions", {}) or {}, score_norm, default_score
        )
        density_count = sum(len(v) for v in preds.values())
        density_bin = get_density_bin(density_count, density_thresholds)

        for cls, pred_list in preds.items():
            gt_boxes = gt.get(cls, [])
            gt_boxes = [normalize_box(box) for box in gt_boxes]
            gt_boxes = [box for box in gt_boxes if box is not None]
            matched = [False] * len(gt_boxes)
            pred_list = sorted(pred_list, key=lambda x: x[1], reverse=True)

            for bbox, score in pred_list:
                best_iou = 0.0
                best_idx = -1
                for idx, gt_box in enumerate(gt_boxes):
                    if matched[idx]:
                        continue
                    iou = iou_xyxy(bbox, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                label = 0
                if best_iou >= iou_thr and best_idx >= 0:
                    matched[best_idx] = True
                    label = 1

                prior_entry = ambiguity_prior.get(cls, {})
                area = box_area(bbox)
                samples.append(
                    PredictionSample(
                        image_path=image_path,
                        pred_class=cls,
                        score=score,
                        label=label,
                        x0=bbox[0],
                        y0=bbox[1],
                        x1=bbox[2],
                        y1=bbox[3],
                        area=area,
                        size_bin=get_size_bin(area),
                        density_count=density_count,
                        density_bin=density_bin,
                        ambiguity_score=prior_entry.get("ambiguity_score"),
                        ambiguity_bin=prior_entry.get("ambiguity_bin", "unknown"),
                    )
                )
    return samples


def build_ambiguity_prior(
    data: List[Dict],
    iou_thr: float,
    score_norm: float,
    default_score: float,
    min_support: int,
) -> Dict:
    confusion = defaultdict(lambda: defaultdict(int))

    for item in data:
        gt_boxes = flatten_gt(item.get("gt", {}) or {})
        preds = extract_predictions(
            item.get("extracted_predictions", {}) or {}, score_norm, default_score
        )

        flat_preds = []
        for pred_cls, pred_list in preds.items():
            for bbox, score in pred_list:
                flat_preds.append((pred_cls, bbox, score))
        flat_preds.sort(key=lambda x: x[2], reverse=True)

        used_gt = [False] * len(gt_boxes)
        for pred_cls, pred_box, _score in flat_preds:
            best_iou = 0.0
            best_idx = -1
            for idx, (_gt_cls, gt_box) in enumerate(gt_boxes):
                if used_gt[idx]:
                    continue
                iou = iou_xyxy(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_iou >= iou_thr and best_idx >= 0:
                used_gt[best_idx] = True
                gt_cls = gt_boxes[best_idx][0]
                confusion[pred_cls][gt_cls] += 1

    class_stats: Dict[str, Dict] = {}
    supported_scores = []
    for pred_cls, counts in confusion.items():
        total = int(sum(counts.values()))
        correct = int(counts.get(pred_cls, 0))
        ambiguity_score = None if total <= 0 else float(1.0 - (correct / total))
        top_confusions = []
        for gt_cls, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if gt_cls == pred_cls:
                continue
            top_confusions.append(
                {
                    "gt_class": gt_cls,
                    "count": int(cnt),
                    "rate_within_pred_class": float(cnt / total) if total > 0 else 0.0,
                }
            )
        class_stats[pred_cls] = {
            "support": total,
            "self_class_rate": float(correct / total) if total > 0 else None,
            "ambiguity_score": ambiguity_score,
            "top_confusions": top_confusions[:5],
        }
        if ambiguity_score is not None and total >= min_support:
            supported_scores.append(ambiguity_score)

    thresholds = None
    if supported_scores:
        q1, q2 = np.quantile(np.asarray(supported_scores, dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0])
        thresholds = [float(q1), float(q2)]

    for pred_cls, stats in class_stats.items():
        score = stats["ambiguity_score"]
        support = stats["support"]
        if thresholds is None or score is None or support < min_support:
            stats["ambiguity_bin"] = "unknown"
        elif score <= thresholds[0] + EPS:
            stats["ambiguity_bin"] = "low"
        elif score <= thresholds[1] + EPS:
            stats["ambiguity_bin"] = "medium"
        else:
            stats["ambiguity_bin"] = "high"

    return {
        "definition": (
            "For each predicted class c_pred, greedily match predictions to GT boxes regardless of class "
            f"using IoU >= {iou_thr:.2f}. Then ambiguity_score(c_pred) = 1 - P(c_gt = c_pred | matched overlap). "
            "This uses only the predicted class at deployment time once the class-level prior is learned offline."
        ),
        "iou_thr": iou_thr,
        "min_support": min_support,
        "binning": {
            "type": "tertile_quantiles_over_supported_classes",
            "thresholds": thresholds,
            "supported_class_count": int(len(supported_scores)),
        },
        "class_stats": class_stats,
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, bins: int) -> Dict:
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    bin_acc = []
    bin_conf = []
    bin_count = []
    ece = 0.0

    for i in range(bins):
        lo = bin_edges[i]
        hi = bin_edges[i + 1]
        if i == bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not mask.any():
            bin_acc.append(0.0)
            bin_conf.append(0.0)
            bin_count.append(0)
            continue
        p = probs[mask]
        y = labels[mask]
        acc = float(y.mean())
        conf = float(p.mean())
        cnt = int(mask.sum())
        bin_acc.append(acc)
        bin_conf.append(conf)
        bin_count.append(cnt)
        ece += (cnt / len(probs)) * abs(acc - conf)

    mce = max((abs(a - c) for a, c in zip(bin_acc, bin_conf)), default=0.0)
    return {
        "ece": float(ece),
        "mce": float(mce),
        "bin_edges": bin_edges.tolist(),
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_count": bin_count,
    }


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probs - labels) ** 2)) if len(probs) > 0 else 0.0


def summarize_metrics(samples: List[PredictionSample], ece_bins: int) -> Dict:
    if not samples:
        return {
            "num_predictions": 0,
            "positive_rate": 0.0,
            "mean_score": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "mce": 0.0,
        }
    probs = np.asarray([s.score for s in samples], dtype=np.float64)
    labels = np.asarray([s.label for s in samples], dtype=np.int64)
    ece_info = compute_ece(probs, labels, ece_bins)
    return {
        "num_predictions": int(len(samples)),
        "positive_rate": float(labels.mean()),
        "mean_score": float(probs.mean()),
        "brier": compute_brier(probs, labels),
        "ece": ece_info["ece"],
        "mce": ece_info["mce"],
    }


def score_bin_edges(num_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, num_bins + 1)


def assign_score_bin(score: float, edges: np.ndarray) -> str:
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        if i == len(edges) - 2:
            if lo <= score <= hi:
                return f"[{lo:.1f},{hi:.1f}]"
        elif lo <= score < hi:
            return f"[{lo:.1f},{hi:.1f})"
    return f"[{edges[-2]:.1f},{edges[-1]:.1f}]"


def build_evidence_a(
    samples: List[PredictionSample], condition_key: str, ece_bins: int
) -> Dict[str, Dict]:
    grouped = defaultdict(list)
    for sample in samples:
        grouped[getattr(sample, condition_key)].append(sample)
    out = {}
    for cond_value in sorted(grouped.keys()):
        out[cond_value] = summarize_metrics(grouped[cond_value], ece_bins)
    return out


def build_evidence_b(
    samples: List[PredictionSample],
    condition_key: str,
    num_score_bins: int,
    min_shift_count: int,
) -> Dict:
    edges = score_bin_edges(num_score_bins)
    grouped = defaultdict(lambda: defaultdict(list))

    for sample in samples:
        score_bin = assign_score_bin(sample.score, edges)
        cond_value = getattr(sample, condition_key)
        grouped[score_bin][cond_value].append(sample)

    score_bin_rows = []
    gap_rows = []
    shift_num = 0.0
    shift_den = 0.0

    for score_bin in [assign_score_bin(float((edges[i] + edges[i + 1]) / 2.0), edges) for i in range(len(edges) - 1)]:
        cond_groups = grouped.get(score_bin, {})
        valid_accs = []
        valid_counts = []
        for cond_value in sorted(cond_groups.keys()):
            cond_samples = cond_groups[cond_value]
            labels = np.asarray([s.label for s in cond_samples], dtype=np.float64)
            probs = np.asarray([s.score for s in cond_samples], dtype=np.float64)
            row = {
                "score_bin": score_bin,
                "condition_bin": cond_value,
                "count": int(len(cond_samples)),
                "accuracy": float(labels.mean()) if len(labels) > 0 else None,
                "mean_score": float(probs.mean()) if len(probs) > 0 else None,
                "brier": compute_brier(probs, labels) if len(labels) > 0 else None,
                "used_for_shift": False,
            }
            score_bin_rows.append(row)
            if cond_value != "unknown" and len(cond_samples) >= min_shift_count:
                valid_accs.append(float(labels.mean()))
                valid_counts.append(int(len(cond_samples)))
                row["used_for_shift"] = True

        if len(valid_accs) >= 2:
            gap = float(max(valid_accs) - min(valid_accs))
            weight = float(sum(valid_counts))
            gap_rows.append(
                {
                    "score_bin": score_bin,
                    "gap": gap,
                    "weight": weight,
                    "min_count_per_used_condition": min(valid_counts),
                    "num_used_condition_bins": len(valid_counts),
                }
            )
            shift_num += gap * weight
            shift_den += weight

    shift_gap = None if shift_den <= 0 else float(shift_num / shift_den)
    max_gap = None if not gap_rows else float(max(row["gap"] for row in gap_rows))
    return {
        "score_bin_edges": edges.tolist(),
        "min_shift_count": int(min_shift_count),
        "shift_gap": shift_gap,
        "max_gap": max_gap,
        "gap_by_score_bin": gap_rows,
        "score_condition_rows": score_bin_rows,
    }


def write_json(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_samples_csv(path: str, samples: List[PredictionSample]) -> None:
    fieldnames = [
        "image_path",
        "pred_class",
        "score",
        "label",
        "x0",
        "y0",
        "x1",
        "y1",
        "area",
        "size_bin",
        "density_count",
        "density_bin",
        "ambiguity_score",
        "ambiguity_bin",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))


def write_score_condition_csv(path: str, analysis_summary: Dict) -> None:
    fieldnames = [
        "variable",
        "score_bin",
        "condition_bin",
        "count",
        "accuracy",
        "mean_score",
        "brier",
        "used_for_shift",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for variable, payload in analysis_summary.items():
            for row in payload["evidence_b"]["score_condition_rows"]:
                out = dict(row)
                out["variable"] = variable
                writer.writerow(out)


def derive_output_prefix(input_jsonl: str, output_prefix: Optional[str]) -> str:
    if output_prefix:
        return output_prefix
    stem, _ = os.path.splitext(input_jsonl)
    return stem + ".condition_shift"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze conditional confidence shift for native MLLM detection. "
            "This script first proves conditional shift before any conditioned calibration."
        )
    )
    parser.add_argument("--pred_jsonl", required=True, help="Prediction JSONL with gt and extracted_predictions.")
    parser.add_argument("--output_prefix", default=None, help="Output prefix for json/csv sidecars.")
    parser.add_argument("--iou_thr", type=float, default=0.5, help="TP definition: same-class IoU threshold.")
    parser.add_argument(
        "--ambiguity_iou_thr",
        type=float,
        default=0.5,
        help="IoU threshold used to build class ambiguity prior with class-agnostic matching.",
    )
    parser.add_argument("--score_norm", type=float, default=100.0)
    parser.add_argument("--default_score", type=float, default=DEFAULT_SCORE)
    parser.add_argument(
        "--density_thresholds",
        default="20,50",
        help="Comma-separated thresholds for per-image predicted-box count bins.",
    )
    parser.add_argument("--prior_ratio", type=float, default=0.3, help="Image-level ratio used to fit ambiguity prior.")
    parser.add_argument("--seed", type=int, default=42, help="Stable hash seed for the image-level split.")
    parser.add_argument("--ece_bins", type=int, default=10)
    parser.add_argument("--score_bins", type=int, default=10, help="Score bins used in evidence B.")
    parser.add_argument(
        "--min_ambiguity_support",
        type=int,
        default=20,
        help="Minimum matched-overlap support for a class to receive a non-unknown ambiguity bin.",
    )
    parser.add_argument(
        "--min_shift_count",
        type=int,
        default=20,
        help="Minimum per-cell count to include a condition bin in shift_gap for a given score bin.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.prior_ratio < 1.0):
        raise ValueError("--prior_ratio must be in (0, 1).")

    density_thresholds = parse_int_list(args.density_thresholds)
    if density_thresholds != sorted(density_thresholds):
        raise ValueError("--density_thresholds must be sorted ascending.")

    data = load_jsonl(args.pred_jsonl)
    prior_data, eval_data = stable_split(data, args.prior_ratio, args.seed)
    if not prior_data or not eval_data:
        raise RuntimeError(
            "Stable split produced an empty prior or eval split. Adjust --prior_ratio or use a larger jsonl."
        )

    ambiguity_prior = build_ambiguity_prior(
        prior_data,
        args.ambiguity_iou_thr,
        args.score_norm,
        args.default_score,
        args.min_ambiguity_support,
    )
    class_prior_map = ambiguity_prior["class_stats"]

    eval_samples = build_prediction_samples(
        eval_data,
        args.iou_thr,
        args.score_norm,
        args.default_score,
        density_thresholds,
        class_prior_map,
    )
    if not eval_samples:
        raise RuntimeError("No valid prediction samples found in the evaluation split.")

    overall_metrics = summarize_metrics(eval_samples, args.ece_bins)
    analysis_summary = {}
    for variable, condition_key in [
        ("size", "size_bin"),
        ("density", "density_bin"),
        ("ambiguity", "ambiguity_bin"),
    ]:
        analysis_summary[variable] = {
            "condition_key": condition_key,
            "evidence_a": build_evidence_a(eval_samples, condition_key, args.ece_bins),
            "evidence_b": build_evidence_b(
                eval_samples,
                condition_key,
                args.score_bins,
                args.min_shift_count,
            ),
        }

    output_prefix = derive_output_prefix(args.pred_jsonl, args.output_prefix)
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    summary_path = output_prefix + ".summary.json"
    prior_path = output_prefix + ".ambiguity_prior.json"
    samples_csv_path = output_prefix + ".samples.csv"
    score_condition_csv_path = output_prefix + ".score_condition.csv"

    summary = {
        "config": {
            "pred_jsonl": args.pred_jsonl,
            "iou_thr": args.iou_thr,
            "ambiguity_iou_thr": args.ambiguity_iou_thr,
            "score_norm": args.score_norm,
            "default_score": args.default_score,
            "density_thresholds": density_thresholds,
            "prior_ratio": args.prior_ratio,
            "seed": args.seed,
            "ece_bins": args.ece_bins,
            "score_bins": args.score_bins,
            "min_ambiguity_support": args.min_ambiguity_support,
            "min_shift_count": args.min_shift_count,
        },
        "split_summary": {
            "total_images": int(len(data)),
            "prior_images": int(len(prior_data)),
            "eval_images": int(len(eval_data)),
            "eval_predictions": int(len(eval_samples)),
        },
        "overall_metrics": overall_metrics,
        "analysis": analysis_summary,
        "artifacts": {
            "summary_json": summary_path,
            "ambiguity_prior_json": prior_path,
            "samples_csv": samples_csv_path,
            "score_condition_csv": score_condition_csv_path,
        },
    }

    write_json(summary_path, summary)
    write_json(prior_path, ambiguity_prior)
    write_samples_csv(samples_csv_path, eval_samples)
    write_score_condition_csv(score_condition_csv_path, analysis_summary)

    print("Saved:")
    print(f"  {summary_path}")
    print(f"  {prior_path}")
    print(f"  {samples_csv_path}")
    print(f"  {score_condition_csv_path}")
    print("Shift gap summary:")
    for variable in ["size", "density", "ambiguity"]:
        payload = analysis_summary[variable]["evidence_b"]
        print(
            f"  {variable}: shift_gap={payload['shift_gap']} max_gap={payload['max_gap']}"
        )


if __name__ == "__main__":
    main()
