import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

try:
    from . import conditional_shift_analysis as csa
except ImportError:
    import conditional_shift_analysis as csa

EPS = 1e-6
CANONICAL_VAR_ORDER = ("size", "density", "ambiguity")
VAR_TO_ATTR = {
    "size": "size_bin",
    "density": "density_bin",
    "ambiguity": "ambiguity_bin",
}
ALLOWED_PAIRS = {
    ("size", "density"),
    ("size", "ambiguity"),
    ("density", "ambiguity"),
}
ALLOWED_PAIR_SETS = {frozenset(pair) for pair in ALLOWED_PAIRS}


@dataclass(frozen=True)
class GroupSpec:
    level: str
    label: str
    attrs: Tuple[str, ...]


@dataclass
class IsotonicCalibrator:
    xs: np.ndarray
    ys: np.ndarray

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.xs.size == 0:
            return np.clip(scores, 0.0, 1.0)
        scores = np.asarray(scores, dtype=np.float64)
        idx = np.searchsorted(self.xs, scores, side="right") - 1
        idx = np.clip(idx, 0, len(self.ys) - 1)
        out = self.ys[idx]
        out = np.where(scores <= self.xs[0], self.ys[0], out)
        out = np.where(scores >= self.xs[-1], self.ys[-1], out)
        return np.clip(out, 0.0, 1.0)

    def to_dict(self) -> Dict:
        return {
            "type": "isotonic",
            "score_points": self.xs.tolist(),
            "calibrated_points": self.ys.tolist(),
        }


@dataclass
class BetaCalibrator:
    a: float
    b: float
    c: float
    eps: float = EPS

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float64)
        s = np.clip(scores, self.eps, 1.0 - self.eps)
        logits = self.a * np.log(s) + self.b * np.log(1.0 - s) + self.c
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))

    def to_dict(self) -> Dict:
        return {
            "type": "beta",
            "a": float(self.a),
            "b": float(self.b),
            "c": float(self.c),
            "eps": float(self.eps),
        }


def fit_isotonic(scores: np.ndarray, labels: np.ndarray) -> IsotonicCalibrator:
    if len(scores) == 0:
        return IsotonicCalibrator(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    order = np.argsort(scores)
    scores = scores[order]
    labels = labels[order]

    uniq_scores, inv = np.unique(scores, return_inverse=True)
    sum_y = np.bincount(inv, weights=labels.astype(np.float64))
    count = np.bincount(inv)
    means = sum_y / np.maximum(count, 1)

    blocks = []
    for x, mean, w in zip(uniq_scores.tolist(), means.tolist(), count.tolist()):
        block = {"start": x, "end": x, "sum": mean * w, "weight": float(w)}
        blocks.append(block)
        while len(blocks) >= 2:
            prev = blocks[-2]
            cur = blocks[-1]
            if prev["sum"] / prev["weight"] <= cur["sum"] / cur["weight"]:
                break
            merged = {
                "start": prev["start"],
                "end": cur["end"],
                "sum": prev["sum"] + cur["sum"],
                "weight": prev["weight"] + cur["weight"],
            }
            blocks[-2:] = [merged]

    xs = []
    ys = []
    for block in blocks:
        xs.append(block["start"])
        ys.append(block["sum"] / block["weight"])
    return IsotonicCalibrator(np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64))


def fit_beta(scores: np.ndarray, labels: np.ndarray, l2: float = 1e-6) -> BetaCalibrator:
    if len(scores) == 0:
        return BetaCalibrator(1.0, -1.0, 0.0)

    s = np.clip(scores.astype(np.float64), EPS, 1.0 - EPS)
    y = labels.astype(np.float64)
    base_rate = float(np.clip(y.mean(), EPS, 1.0 - EPS))
    init = np.array([1.0, -1.0, math.log(base_rate / (1.0 - base_rate))], dtype=np.float64)

    def objective(params: np.ndarray) -> float:
        a, b, c = params
        logits = a * np.log(s) + b * np.log(1.0 - s) + c
        logits = np.clip(logits, -60.0, 60.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        loss = -np.mean(y * np.log(probs + EPS) + (1.0 - y) * np.log(1.0 - probs + EPS))
        reg = l2 * float(np.dot(params, params))
        return float(loss + reg)

    result = minimize(objective, init, method="L-BFGS-B")
    params = result.x if result.success else init
    return BetaCalibrator(float(params[0]), float(params[1]), float(params[2]))


def fit_calibrator(scores: np.ndarray, labels: np.ndarray, method: str):
    if method == "beta":
        return fit_beta(scores, labels)
    if method == "isotonic":
        return fit_isotonic(scores, labels)
    raise ValueError(f"Unsupported method: {method}")


def calibrator_from_dict(payload: Dict):
    calibrator_type = payload["type"]
    if calibrator_type == "beta":
        return BetaCalibrator(
            a=float(payload["a"]),
            b=float(payload["b"]),
            c=float(payload["c"]),
            eps=float(payload.get("eps", EPS)),
        )
    if calibrator_type == "isotonic":
        return IsotonicCalibrator(
            xs=np.asarray(payload["score_points"], dtype=np.float64),
            ys=np.asarray(payload["calibrated_points"], dtype=np.float64),
        )
    raise ValueError(f"Unsupported calibrator type: {calibrator_type}")


def parse_pair_order(value: str) -> List[Tuple[str, str]]:
    combos = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        parts = tuple(part.strip() for part in raw.split("+") if part.strip())
        if len(parts) != 2:
            raise ValueError(f"Invalid pair spec: {raw}")
        pair_set = frozenset(parts)
        if pair_set not in ALLOWED_PAIR_SETS:
            raise ValueError(f"Unsupported pair spec: {raw}")
        canonical = tuple(var for var in CANONICAL_VAR_ORDER if var in pair_set)
        combos.append(canonical)
    if len(set(combos)) != len(combos):
        raise ValueError("--pair_backoff_order contains duplicate entries.")
    return combos


def parse_single_order(value: str) -> List[str]:
    out = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if raw not in VAR_TO_ATTR:
            raise ValueError(f"Unsupported single fallback variable: {raw}")
        out.append(raw)
    if len(set(out)) != len(out):
        raise ValueError("--single_backoff_order contains duplicate entries.")
    return out


def build_ordered_specs(pair_order: List[Tuple[str, str]], single_order: List[str]) -> List[GroupSpec]:
    specs = [GroupSpec("triple", "size+density+ambiguity", ("size_bin", "density_bin", "ambiguity_bin"))]
    for pair in pair_order:
        specs.append(GroupSpec("pair", "+".join(pair), tuple(VAR_TO_ATTR[v] for v in pair)))
    for var in single_order:
        specs.append(GroupSpec("single", var, (VAR_TO_ATTR[var],)))
    specs.append(GroupSpec("global", "global", tuple()))
    return specs


def make_group_id(spec: GroupSpec, values: Tuple[str, ...]) -> str:
    if spec.level == "global":
        return "global"
    name_parts = []
    for attr, value in zip(spec.attrs, values):
        attr_name = attr.replace("_bin", "")
        name_parts.append(f"{attr_name}={value}")
    return f"{spec.level}:{spec.label}|" + "|".join(name_parts)


def build_group_meta(group_id: str, spec: GroupSpec, values: Tuple[str, ...], samples: List[csa.PredictionSample]) -> Dict:
    labels = np.asarray([sample.label for sample in samples], dtype=np.int64)
    tp = int(labels.sum())
    fp = int(len(labels) - tp)
    meta = {
        "group_id": group_id,
        "level": spec.level,
        "label": spec.label,
        "attrs": list(spec.attrs),
        "values": list(values),
        "num_predictions": int(len(samples)),
        "num_tp": tp,
        "num_fp": fp,
    }
    return meta


def eligible_group(meta: Dict, min_samples: int, min_tp: int, min_fp: int) -> bool:
    return (
        meta["num_predictions"] >= min_samples
        and meta["num_tp"] >= min_tp
        and meta["num_fp"] >= min_fp
    )


def fit_hierarchical_models(
    samples: List[csa.PredictionSample],
    specs: List[GroupSpec],
    method: str,
    min_samples: int,
    min_tp: int,
    min_fp: int,
):
    all_scores = np.asarray([sample.score for sample in samples], dtype=np.float64)
    all_labels = np.asarray([sample.label for sample in samples], dtype=np.int64)
    global_model = fit_calibrator(all_scores, all_labels, method)
    global_meta = {
        "group_id": "global",
        "level": "global",
        "label": "global",
        "attrs": [],
        "values": [],
        "num_predictions": int(len(samples)),
        "num_tp": int(all_labels.sum()),
        "num_fp": int(len(all_labels) - all_labels.sum()),
        "fit_status": "fitted",
    }

    model_registry = {"global": global_model}
    group_meta = {"global": global_meta}

    for spec in specs:
        if spec.level == "global":
            continue
        grouped = defaultdict(list)
        for sample in samples:
            values = tuple(getattr(sample, attr) for attr in spec.attrs)
            grouped[values].append(sample)

        for values, group_samples in grouped.items():
            group_id = make_group_id(spec, values)
            meta = build_group_meta(group_id, spec, values, group_samples)
            if eligible_group(meta, min_samples, min_tp, min_fp):
                scores = np.asarray([sample.score for sample in group_samples], dtype=np.float64)
                labels = np.asarray([sample.label for sample in group_samples], dtype=np.int64)
                model_registry[group_id] = fit_calibrator(scores, labels, method)
                meta["fit_status"] = "fitted"
            else:
                meta["fit_status"] = "skipped_insufficient_support"
            group_meta[group_id] = meta

    return global_model, model_registry, group_meta


def build_candidate_chain(
    size_bin: str,
    density_bin: str,
    ambiguity_bin: str,
    specs: List[GroupSpec],
) -> List[Tuple[GroupSpec, Tuple[str, ...], str]]:
    attr_values = {
        "size_bin": size_bin,
        "density_bin": density_bin,
        "ambiguity_bin": ambiguity_bin,
    }
    out = []
    for spec in specs:
        if spec.level == "global":
            out.append((spec, tuple(), "global"))
            continue
        values = tuple(attr_values[attr] for attr in spec.attrs)
        out.append((spec, values, make_group_id(spec, values)))
    return out


def select_model_for_bins(
    size_bin: str,
    density_bin: str,
    ambiguity_bin: str,
    specs: List[GroupSpec],
    model_registry: Dict[str, object],
):
    for spec, values, group_id in build_candidate_chain(size_bin, density_bin, ambiguity_bin, specs):
        if group_id in model_registry:
            return model_registry[group_id], spec, values, group_id
    raise RuntimeError("Global calibrator missing from model registry.")


def apply_hierarchical_calibration(
    samples: List[csa.PredictionSample],
    specs: List[GroupSpec],
    model_registry: Dict[str, object],
):
    calibrated_samples = []
    usage_by_level = defaultdict(int)
    usage_by_group = defaultdict(int)

    for sample in samples:
        model, spec, values, group_id = select_model_for_bins(
            sample.size_bin,
            sample.density_bin,
            sample.ambiguity_bin,
            specs,
            model_registry,
        )
        calibrated = float(model.transform(np.array([sample.score], dtype=np.float64))[0])
        calibrated_samples.append(
            csa.PredictionSample(
                image_path=sample.image_path,
                pred_class=sample.pred_class,
                score=calibrated,
                label=sample.label,
                x0=sample.x0,
                y0=sample.y0,
                x1=sample.x1,
                y1=sample.y1,
                area=sample.area,
                size_bin=sample.size_bin,
                density_count=sample.density_count,
                density_bin=sample.density_bin,
                ambiguity_score=sample.ambiguity_score,
                ambiguity_bin=sample.ambiguity_bin,
            )
        )
        usage_by_level[spec.level] += 1
        usage_by_group[group_id] += 1

    usage_summary = {
        "by_level": dict(sorted(usage_by_level.items())),
        "by_group": [
            {"group_id": group_id, "count": int(count)}
            for group_id, count in sorted(usage_by_group.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }
    return calibrated_samples, usage_summary


def build_ambiguity_prior_for_condition(
    data: List[Dict],
    ambiguity_prior_json: Optional[str],
    ambiguity_iou_thr: float,
    score_norm: float,
    default_score: float,
    min_support: int,
) -> Tuple[Dict[str, Dict], Optional[Dict]]:
    if ambiguity_prior_json:
        with open(ambiguity_prior_json, "r", encoding="utf-8") as f:
            prior = json.load(f)
    else:
        prior = csa.build_ambiguity_prior(
            data,
            ambiguity_iou_thr,
            score_norm,
            default_score,
            min_support,
        )
    return prior["class_stats"], prior


def scale_output_score(prob: float, score_norm: float, output_score_scale: str) -> float:
    if output_score_scale == "prob":
        return float(prob)
    return float(prob * score_norm)


def transform_jsonl_scores(
    data: List[Dict],
    density_thresholds: List[int],
    ambiguity_prior_map: Dict[str, Dict],
    score_norm: float,
    default_score: float,
    output_score_scale: str,
    specs: List[GroupSpec],
    model_registry: Dict[str, object],
) -> Tuple[List[Dict], Dict]:
    out = []
    usage_by_level = defaultdict(int)
    usage_by_group = defaultdict(int)

    for item in data:
        copied = json.loads(json.dumps(item))
        preds = copied.get("extracted_predictions", {}) or {}
        pred_items = csa.extract_predictions(preds, score_norm, default_score)
        density_count = sum(len(v) for v in pred_items.values())
        density_bin = csa.get_density_bin(density_count, density_thresholds)

        for cls, items in preds.items():
            cls_key = str(cls).lower().strip()
            if not isinstance(items, list):
                continue
            new_items = []
            ambiguity_entry = ambiguity_prior_map.get(cls_key, {})
            ambiguity_bin = ambiguity_entry.get("ambiguity_bin", "unknown")
            ambiguity_score = ambiguity_entry.get("ambiguity_score")

            for pred in items:
                if isinstance(pred, dict):
                    bbox = csa.normalize_box(pred.get("bbox"))
                    raw_score = pred.get("score")
                    pred_obj = pred
                else:
                    bbox = csa.normalize_box(pred)
                    raw_score = None
                    pred_obj = {"bbox": pred}
                if bbox is None:
                    new_items.append(pred_obj)
                    continue

                score_01 = csa.normalize_score(raw_score, score_norm, default_score)
                size_bin = csa.get_size_bin(csa.box_area(bbox))
                model, spec, values, group_id = select_model_for_bins(
                    size_bin,
                    density_bin,
                    ambiguity_bin,
                    specs,
                    model_registry,
                )
                calibrated = float(model.transform(np.array([score_01], dtype=np.float64))[0])
                pred_obj["score_raw"] = raw_score
                pred_obj["score_raw_01"] = score_01
                pred_obj["score"] = scale_output_score(calibrated, score_norm, output_score_scale)
                pred_obj["score_calibrated_01"] = calibrated
                pred_obj["score_calibration_group_id"] = group_id
                pred_obj["score_calibration_level"] = spec.level
                pred_obj["score_calibration_label"] = spec.label
                pred_obj["score_condition_size_bin"] = size_bin
                pred_obj["score_condition_density_bin"] = density_bin
                pred_obj["score_condition_ambiguity_bin"] = ambiguity_bin
                pred_obj["score_condition_ambiguity_score"] = ambiguity_score
                new_items.append(pred_obj)

                usage_by_level[spec.level] += 1
                usage_by_group[group_id] += 1
            preds[cls] = new_items
        out.append(copied)

    usage_summary = {
        "by_level": dict(sorted(usage_by_level.items())),
        "by_group": [
            {"group_id": group_id, "count": int(count)}
            for group_id, count in sorted(usage_by_group.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }
    return out, usage_summary


def save_jsonl(path: str, data: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def derive_output_prefix(input_jsonl: str, output_prefix: Optional[str], method: str) -> str:
    if output_prefix:
        return output_prefix
    stem, _ = os.path.splitext(input_jsonl)
    return f"{stem}.hierarchical_{method}_conditioned"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the final hierarchical conditioned calibrator with group key "
            "(size_bin, density_bin, ambiguity_bin) and explicit backoff."
        )
    )
    parser.add_argument("--mode", choices=["split", "fit_apply", "apply_only"], default="split",
                        help="split: fit on 20%% of images and report on the remainder; fit_apply: calibration-set diagnostics only.")
    parser.add_argument("--calibration_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pred_jsonl", required=True)
    parser.add_argument("--model_json", default=None, help="Existing fitted model json for --mode apply_only.")
    parser.add_argument("--method", choices=["beta", "isotonic"], default="beta")
    parser.add_argument("--output_prefix", default=None)
    parser.add_argument("--iou_thr", type=float, default=0.5)
    parser.add_argument("--ambiguity_iou_thr", type=float, default=0.5)
    parser.add_argument("--score_norm", type=float, default=100.0)
    parser.add_argument("--default_score", type=float, default=csa.DEFAULT_SCORE)
    parser.add_argument("--density_thresholds", default="20,50")
    parser.add_argument("--ece_bins", type=int, default=10)
    parser.add_argument("--min_ambiguity_support", type=int, default=20)
    parser.add_argument("--ambiguity_prior_json", default=None)
    parser.add_argument(
        "--pair_backoff_order",
        default="size+ambiguity,size+density,density+ambiguity",
        help="Comma-separated pair fallback order.",
    )
    parser.add_argument(
        "--single_backoff_order",
        default="size,ambiguity,density",
        help="Comma-separated single-variable fallback order.",
    )
    parser.add_argument("--min_group_samples", type=int, default=None)
    parser.add_argument("--min_group_tp", type=int, default=None)
    parser.add_argument("--min_group_fp", type=int, default=None)
    parser.add_argument("--output_score_scale", choices=["original", "prob"], default="original")
    return parser.parse_args()


def resolve_thresholds(args: argparse.Namespace) -> Tuple[int, int, int]:
    if args.method == "beta":
        default_values = (200, 20, 20)
    else:
        default_values = (500, 50, 50)
    min_samples = args.min_group_samples if args.min_group_samples is not None else default_values[0]
    min_tp = args.min_group_tp if args.min_group_tp is not None else default_values[1]
    min_fp = args.min_group_fp if args.min_group_fp is not None else default_values[2]
    return min_samples, min_tp, min_fp


def has_ground_truth(data: List[Dict]) -> bool:
    return bool(data) and all(isinstance(item.get("gt"), dict) for item in data)


def image_hashes(data: List[Dict]) -> List[str]:
    ids = [str(item.get("image_path") or item.get("image_name") or "") for item in data]
    if any(not image_id for image_id in ids):
        raise ValueError("Each record requires image_path or image_name for image-level splitting.")
    return sorted({hashlib.sha256(image_id.encode("utf-8")).hexdigest() for image_id in ids})


def split_calibration_data(data: List[Dict], ratio: float, seed: int):
    if not 0.0 < ratio < 1.0:
        raise ValueError("calibration_ratio must be between 0 and 1.")
    image_hashes(data)
    keys = sorted({str(item.get("image_path") or item.get("image_name")) for item in data},
                  key=lambda key: hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest())
    if len(keys) < 2:
        raise ValueError("Held-out evaluation requires at least two distinct images.")
    count = min(len(keys) - 1, max(1, math.ceil(len(keys) * ratio)))
    fit_keys = set(keys[:count])
    fit_data, eval_data = [], []
    for item in data:
        key = str(item.get("image_path") or item.get("image_name"))
        (fit_data if key in fit_keys else eval_data).append(item)
    return fit_data, eval_data


def summarize_by_condition(samples: List[csa.PredictionSample], ece_bins: int) -> Dict[str, Dict]:
    return {
        "size": csa.build_evidence_a(samples, "size_bin", ece_bins),
        "density": csa.build_evidence_a(samples, "density_bin", ece_bins),
        "ambiguity": csa.build_evidence_a(samples, "ambiguity_bin", ece_bins),
    }


def summarize_fit_meta(group_meta: Dict[str, Dict]) -> Dict:
    by_level = defaultdict(lambda: {"fitted": 0, "skipped_insufficient_support": 0})
    for meta in group_meta.values():
        status = meta.get("fit_status", "fitted")
        by_level[meta["level"]][status] += 1
    return {level: payload for level, payload in sorted(by_level.items())}


def load_fitted_model(model_json: str):
    with open(model_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    config = payload["config"]
    pair_order = parse_pair_order(",".join(config["pair_backoff_order"]))
    single_order = parse_single_order(",".join(config["single_backoff_order"]))
    specs = build_ordered_specs(pair_order, single_order)
    model_registry = {
        group_id: calibrator_from_dict(model_dict)
        for group_id, model_dict in payload["models"].items()
    }
    ambiguity_prior_payload = payload.get("ambiguity_prior")
    ambiguity_prior_map = {}
    if ambiguity_prior_payload is not None:
        ambiguity_prior_map = ambiguity_prior_payload.get("class_stats", {})
    return payload, config, specs, model_registry, ambiguity_prior_map, ambiguity_prior_payload


def build_summary_payload(
    data: List[Dict],
    transformed_data: List[Dict],
    specs: List[GroupSpec],
    model_registry: Dict[str, object],
    ambiguity_prior_map: Dict[str, Dict],
    density_thresholds: List[int],
    iou_thr: float,
    score_norm: float,
    default_score: float,
    ece_bins: int,
    sample_usage: Dict,
    transformed_usage: Dict,
    output_score_norm: Optional[float] = None,
) -> Dict:
    summary = {
        "sample_usage": sample_usage,
        "transformed_usage": transformed_usage,
    }
    if not has_ground_truth(data):
        summary["evaluation_note"] = "Ground truth missing in jsonl; only transformed outputs and usage statistics are available."
        return summary

    before_samples = csa.build_prediction_samples(
        data,
        iou_thr,
        score_norm,
        default_score,
        density_thresholds,
        ambiguity_prior_map,
    )
    after_samples = csa.build_prediction_samples(
        transformed_data,
        iou_thr,
        score_norm if output_score_norm is None else output_score_norm,
        default_score,
        density_thresholds,
        ambiguity_prior_map,
    )
    summary["overall_before"] = csa.summarize_metrics(before_samples, ece_bins)
    summary["overall_after"] = csa.summarize_metrics(after_samples, ece_bins)
    summary["by_condition_before"] = summarize_by_condition(before_samples, ece_bins)
    summary["by_condition_after"] = summarize_by_condition(after_samples, ece_bins)
    return summary


def main() -> None:
    args = parse_args()
    data = csa.load_jsonl(args.pred_jsonl)
    if args.mode in {"split", "fit_apply"}:
        if not has_ground_truth(data):
            raise ValueError("Calibration fitting requires a gt object in every record (empty gt is allowed).")
        if args.mode == "split":
            fit_data, data = split_calibration_data(data, args.calibration_ratio, args.seed)
        else:
            fit_data = data
            print("Calibration-set diagnostics: these metrics are not held-out evaluation.")
        density_thresholds = csa.parse_int_list(args.density_thresholds)
        pair_order = parse_pair_order(args.pair_backoff_order)
        single_order = parse_single_order(args.single_backoff_order)
        specs = build_ordered_specs(pair_order, single_order)
        min_samples, min_tp, min_fp = resolve_thresholds(args)

        ambiguity_prior_map, ambiguity_prior_payload = build_ambiguity_prior_for_condition(
            fit_data,
            args.ambiguity_prior_json,
            args.ambiguity_iou_thr,
            args.score_norm,
            args.default_score,
            args.min_ambiguity_support,
        )

        samples = csa.build_prediction_samples(
            fit_data,
            args.iou_thr,
            args.score_norm,
            args.default_score,
            density_thresholds,
            ambiguity_prior_map,
        )
        if not samples:
            raise RuntimeError("No prediction samples found.")

        _global_model, model_registry, group_meta = fit_hierarchical_models(
            samples,
            specs,
            args.method,
            min_samples,
            min_tp,
            min_fp,
        )
        evaluation_samples = csa.build_prediction_samples(
            data, args.iou_thr, args.score_norm, args.default_score,
            density_thresholds, ambiguity_prior_map,
        )
        calibrated_samples, sample_usage = apply_hierarchical_calibration(
            evaluation_samples,
            specs,
            model_registry,
        )
        transformed_data, transformed_usage = transform_jsonl_scores(
            data,
            density_thresholds,
            ambiguity_prior_map,
            args.score_norm,
            args.default_score,
            args.output_score_scale,
            specs,
            model_registry,
        )

        output_prefix = derive_output_prefix(args.pred_jsonl, args.output_prefix, args.method)
        os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
        output_jsonl = output_prefix + ".jsonl"
        model_json = output_prefix + ".model.json"
        summary_json = output_prefix + ".summary.json"
        save_jsonl(output_jsonl, transformed_data)

        serialized_models = {
            group_id: model.to_dict()
            for group_id, model in model_registry.items()
        }
        model_payload = {
            "method": args.method,
            "calibration_image_hashes": image_hashes(fit_data),
            "note": "Fit on calibration images only. Use disjoint images for reported evaluation.",
            "config": {
                "mode": args.mode,
                "seed": args.seed,
                "calibration_ratio": args.calibration_ratio if args.mode == "split" else None,
                "iou_thr": args.iou_thr,
                "ambiguity_iou_thr": args.ambiguity_iou_thr,
                "score_norm": args.score_norm,
                "default_score": args.default_score,
                "density_thresholds": density_thresholds,
                "pair_backoff_order": ["+".join(pair) for pair in pair_order],
                "single_backoff_order": single_order,
                "min_group_samples": min_samples,
                "min_group_tp": min_tp,
                "min_group_fp": min_fp,
                "output_score_scale": args.output_score_scale,
            },
            "spec_order": [
                {
                    "level": spec.level,
                    "label": spec.label,
                    "attrs": list(spec.attrs),
                }
                for spec in specs
            ],
            "models": serialized_models,
            "group_meta": group_meta,
        }
        if ambiguity_prior_payload is not None:
            model_payload["ambiguity_prior"] = ambiguity_prior_payload
        with open(model_json, "w", encoding="utf-8") as f:
            json.dump(model_payload, f, indent=2, ensure_ascii=False)

        summary = {
            "mode": args.mode,
            "evaluation_scope": "held_out" if args.mode == "split" else "calibration_set_diagnostics",
            "calibration_images": len(image_hashes(fit_data)),
            "evaluation_images": len(image_hashes(data)),
            "pred_jsonl": args.pred_jsonl,
            "output_jsonl": output_jsonl,
            "model_json": model_json,
            "method": args.method,
            "fit_summary_by_level": summarize_fit_meta(group_meta),
        }
        summary.update(
            build_summary_payload(
                data,
                transformed_data,
                specs,
                model_registry,
                ambiguity_prior_map,
                density_thresholds,
                args.iou_thr,
                args.score_norm,
                args.default_score,
                args.ece_bins,
                sample_usage,
                transformed_usage,
                output_score_norm=1.0 if args.output_score_scale == "prob" else args.score_norm,
            )
        )
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("Saved:")
        print(f"  {output_jsonl}")
        print(f"  {model_json}")
        print(f"  {summary_json}")
        if "overall_before" in summary and "overall_after" in summary:
            print("Overall metrics:")
            print(json.dumps({"before": summary["overall_before"], "after": summary["overall_after"]}, indent=2, ensure_ascii=False))
        return

    if not args.model_json:
        raise ValueError("--model_json is required when --mode apply_only.")

    loaded_payload, loaded_config, specs, model_registry, ambiguity_prior_map, _ambiguity_prior_payload = load_fitted_model(args.model_json)
    if set(loaded_payload.get("calibration_image_hashes", [])) & set(image_hashes(data)):
        raise ValueError("Input contains calibration images; apply_only requires a disjoint evaluation set.")
    density_thresholds = loaded_config["density_thresholds"]
    iou_thr = float(loaded_config["iou_thr"])
    score_norm = float(loaded_config["score_norm"])
    default_score = float(loaded_config["default_score"])
    method = loaded_payload["method"]

    samples = csa.build_prediction_samples(
        data,
        iou_thr,
        score_norm,
        default_score,
        density_thresholds,
        ambiguity_prior_map,
    )
    calibrated_samples, sample_usage = apply_hierarchical_calibration(
        samples,
        specs,
        model_registry,
    )
    transformed_data, transformed_usage = transform_jsonl_scores(
        data,
        density_thresholds,
        ambiguity_prior_map,
        score_norm,
        default_score,
        args.output_score_scale,
        specs,
        model_registry,
    )
    output_prefix = derive_output_prefix(args.pred_jsonl, args.output_prefix, method + "_applied")
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    output_jsonl = output_prefix + ".jsonl"
    summary_json = output_prefix + ".summary.json"
    save_jsonl(output_jsonl, transformed_data)

    summary = {
        "mode": "apply_only",
        "pred_jsonl": args.pred_jsonl,
        "output_jsonl": output_jsonl,
        "input_model_json": args.model_json,
        "method": method,
        "loaded_config": loaded_config,
    }
    summary.update(
        build_summary_payload(
            data,
            transformed_data,
            specs,
            model_registry,
            ambiguity_prior_map,
            density_thresholds,
            iou_thr,
            score_norm,
            default_score,
            args.ece_bins,
            sample_usage,
            transformed_usage,
            output_score_norm=1.0 if args.output_score_scale == "prob" else score_norm,
        )
    )
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Saved:")
    print(f"  {output_jsonl}")
    print(f"  {summary_json}")
    if "overall_before" in summary and "overall_after" in summary:
        print("Overall metrics:")
        print(json.dumps({"before": summary["overall_before"], "after": summary["overall_after"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
