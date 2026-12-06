import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

try:
    from . import conditional_shift_analysis as csa
except ImportError:
    import conditional_shift_analysis as csa


EPS = 1e-6
FIT_RATIO = 0.2
FIT_SPLIT_SEED = 42
AMBIGUITY_THRESHOLDS = (0.2, 0.4)


@dataclass
class BetaCalibrator:
    a: float
    b: float
    d: float
    eps: float = EPS

    def transform(self, scores: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(scores, dtype=np.float64), self.eps, 1.0 - self.eps)
        logits = self.a * np.log(p) + self.b * np.log(1.0 - p) + self.d
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))

    def to_dict(self) -> Dict:
        return {
            "type": "beta",
            "a": float(self.a),
            "b": float(self.b),
            "d": float(self.d),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, payload: Dict) -> "BetaCalibrator":
        return cls(
            a=float(payload["a"]),
            b=float(payload["b"]),
            d=float(payload["d"]),
            eps=float(payload.get("eps", EPS)),
        )


IDENTITY_CALIBRATOR = BetaCalibrator(1.0, -1.0, 0.0)


def fit_beta(scores: np.ndarray, labels: np.ndarray) -> Tuple[Optional[BetaCalibrator], Dict]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    num_predictions = int(len(scores))
    num_tp = int(labels.sum())
    num_fp = int(num_predictions - num_tp)

    meta = {
        "num_predictions": num_predictions,
        "num_tp": num_tp,
        "num_fp": num_fp,
    }
    if num_predictions == 0 or num_tp == 0 or num_fp == 0:
        meta["fit_status"] = "identity_fallback_single_class_or_empty"
        return None, meta

    p = np.clip(scores, EPS, 1.0 - EPS)
    identity = np.asarray([1.0, -1.0, 0.0], dtype=np.float64)

    def negative_log_likelihood(params: np.ndarray) -> float:
        a, b, d = params
        logits = a * np.log(p) + b * np.log(1.0 - p) + d
        return float(np.mean(np.logaddexp(0.0, logits) - labels * logits))

    result = minimize(
        negative_log_likelihood,
        identity,
        method="L-BFGS-B",
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        meta["fit_status"] = "identity_fallback_optimizer_failed"
        meta["optimizer_message"] = str(result.message)
        return None, meta

    a, b, d = result.x
    model = BetaCalibrator(float(a), float(b), float(d))
    meta["fit_status"] = "fitted"
    meta["optimizer_message"] = str(result.message)
    meta["negative_log_likelihood"] = float(result.fun)
    return model, meta


def image_key(item: Dict, index: int) -> str:
    key = item.get("image_path") or item.get("image_name")
    if not key:
        raise ValueError("Every record requires a stable image_path or image_name.")
    return str(key)


def split_fit_eval(
    data: List[Dict],
    ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict], Dict]:
    grouped_indices = defaultdict(list)
    for index, item in enumerate(data):
        grouped_indices[image_key(item, index)].append(index)

    ordered_keys = sorted(
        grouped_indices,
        key=lambda key: hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest(),
    )
    num_fit_images = min(
        len(ordered_keys),
        max(1, math.ceil(len(ordered_keys) * ratio)),
    )
    fit_keys = set(ordered_keys[:num_fit_images])
    fit_indices = {
        index
        for key in fit_keys
        for index in grouped_indices[key]
    }
    fit_data = [item for index, item in enumerate(data) if index in fit_indices]
    eval_data = [item for index, item in enumerate(data) if index not in fit_indices]
    split_meta = {
        "fit_ratio": float(ratio),
        "split_seed": int(seed),
        "num_total_images": int(len(ordered_keys)),
        "num_fit_images": int(num_fit_images),
        "num_eval_images": int(len(ordered_keys) - num_fit_images),
    }
    return fit_data, eval_data, split_meta


def build_fixed_threshold_ambiguity_prior(
    fit_data: List[Dict],
    iou_thr: float,
    score_norm: float,
    default_score: float,
    min_support: int,
) -> Dict:
    prior = csa.build_ambiguity_prior(
        fit_data,
        iou_thr,
        score_norm,
        default_score,
        min_support=1,
    )
    low_thr, high_thr = AMBIGUITY_THRESHOLDS
    for stats in prior.get("class_stats", {}).values():
        score = stats.get("ambiguity_score")
        support = int(stats.get("support", 0))
        if score is None or support < min_support:
            ambiguity_bin = "unknown"
        elif score <= low_thr:
            ambiguity_bin = "low"
        elif score <= high_thr:
            ambiguity_bin = "medium"
        else:
            ambiguity_bin = "high"
        stats["ambiguity_bin"] = ambiguity_bin

    prior["binning"] = {"type": "fixed", "thresholds": [float(low_thr), float(high_thr)]}
    prior["thresholds"] = [float(low_thr), float(high_thr)]
    prior["threshold_source"] = "ConfDet fixed thresholds"
    prior["min_support"] = int(min_support)
    return prior


def condition_values(sample: csa.PredictionSample) -> Tuple[str, str, str]:
    return sample.size_bin, sample.density_bin, sample.ambiguity_bin


def condition_group_id(size_bin: str, density_bin: str, ambiguity_bin: str) -> str:
    return (
        f"size={size_bin}|density={density_bin}|ambiguity={ambiguity_bin}"
    )


def fit_condition_models(
    samples: List[csa.PredictionSample],
) -> Tuple[Dict[str, BetaCalibrator], Dict[str, Dict]]:
    grouped = defaultdict(list)
    for sample in samples:
        grouped[condition_values(sample)].append(sample)

    models = {}
    group_meta = {}
    for values, group_samples in sorted(grouped.items()):
        size_bin, density_bin, ambiguity_bin = values
        group_id = condition_group_id(size_bin, density_bin, ambiguity_bin)
        scores = np.asarray([sample.score for sample in group_samples], dtype=np.float64)
        labels = np.asarray([sample.label for sample in group_samples], dtype=np.int64)
        model, meta = fit_beta(scores, labels)
        meta.update(
            {
                "group_id": group_id,
                "size_bin": size_bin,
                "density_bin": density_bin,
                "ambiguity_bin": ambiguity_bin,
            }
        )
        group_meta[group_id] = meta
        if model is not None:
            models[group_id] = model
    return models, group_meta


def choose_model(
    size_bin: str,
    density_bin: str,
    ambiguity_bin: str,
    models: Dict[str, BetaCalibrator],
) -> Tuple[BetaCalibrator, str, str]:
    group_id = condition_group_id(size_bin, density_bin, ambiguity_bin)
    if group_id in models:
        return models[group_id], group_id, "fitted"
    return IDENTITY_CALIBRATOR, group_id, "identity_fallback"


def scale_output_score(probability: float, score_norm: float, output_scale: str) -> float:
    if output_scale == "prob":
        return float(probability)
    return float(probability * score_norm)


def transform_data(
    data: List[Dict],
    models: Dict[str, BetaCalibrator],
    ambiguity_prior_map: Dict[str, Dict],
    density_thresholds: List[int],
    score_norm: float,
    default_score: float,
    output_score_scale: str,
) -> Tuple[List[Dict], Dict]:
    output = []
    usage_by_group = defaultdict(int)
    usage_by_status = defaultdict(int)

    for item in data:
        copied = json.loads(json.dumps(item))
        predictions = copied.get("extracted_predictions", {}) or {}
        extracted = csa.extract_predictions(predictions, score_norm, default_score)
        density_count = sum(len(values) for values in extracted.values())
        density_bin = csa.get_density_bin(density_count, density_thresholds)

        for cls, items in predictions.items():
            if not isinstance(items, list):
                continue
            cls_key = str(cls).lower().strip()
            ambiguity_entry = ambiguity_prior_map.get(cls_key, {})
            ambiguity_bin = ambiguity_entry.get("ambiguity_bin", "unknown")
            ambiguity_score = ambiguity_entry.get("ambiguity_score")
            rewritten_items = []

            for pred in items:
                if isinstance(pred, dict):
                    pred_obj = pred
                    bbox = csa.normalize_box(pred.get("bbox"))
                    raw_score = pred.get("score")
                else:
                    pred_obj = {"bbox": pred}
                    bbox = csa.normalize_box(pred)
                    raw_score = None

                if bbox is None:
                    rewritten_items.append(pred_obj)
                    continue

                raw_probability = csa.normalize_score(
                    raw_score,
                    score_norm,
                    default_score,
                )
                size_bin = csa.get_size_bin(csa.box_area(bbox))
                model, group_id, fit_status = choose_model(
                    size_bin,
                    density_bin,
                    ambiguity_bin,
                    models,
                )
                calibrated_probability = float(
                    model.transform(np.asarray([raw_probability], dtype=np.float64))[0]
                )

                pred_obj["score_raw"] = raw_score
                pred_obj["score_raw_01"] = raw_probability
                pred_obj["score_calibrated_01"] = calibrated_probability
                pred_obj["score"] = scale_output_score(
                    calibrated_probability,
                    score_norm,
                    output_score_scale,
                )
                pred_obj["score_calibration_formula"] = "conditioned_beta_direct"
                pred_obj["score_calibration_group_id"] = group_id
                pred_obj["score_calibration_fit_status"] = fit_status
                pred_obj["score_condition_size_bin"] = size_bin
                pred_obj["score_condition_density_bin"] = density_bin
                pred_obj["score_condition_ambiguity_bin"] = ambiguity_bin
                pred_obj["score_condition_ambiguity_score"] = ambiguity_score
                rewritten_items.append(pred_obj)
                usage_by_group[group_id] += 1
                usage_by_status[fit_status] += 1

            predictions[cls] = rewritten_items
        output.append(copied)

    usage = {
        "by_status": dict(sorted(usage_by_status.items())),
        "by_group": [
            {"group_id": group_id, "count": int(count)}
            for group_id, count in sorted(
                usage_by_group.items(),
                key=lambda pair: (-pair[1], pair[0]),
            )
        ],
    }
    return output, usage


def has_ground_truth(data: List[Dict]) -> bool:
    return bool(data) and all(isinstance(item.get("gt"), dict) for item in data)


def summarize_by_condition(
    samples: List[csa.PredictionSample],
    ece_bins: int,
) -> Dict[str, Dict]:
    return {
        "size": csa.build_evidence_a(samples, "size_bin", ece_bins),
        "density": csa.build_evidence_a(samples, "density_bin", ece_bins),
        "ambiguity": csa.build_evidence_a(samples, "ambiguity_bin", ece_bins),
    }


def evaluate_before_after(
    before_data: List[Dict],
    after_data: List[Dict],
    ambiguity_prior_map: Dict[str, Dict],
    density_thresholds: List[int],
    iou_thr: float,
    score_norm: float,
    default_score: float,
    ece_bins: int,
    output_score_norm: Optional[float] = None,
) -> Dict:
    if not has_ground_truth(before_data):
        return {
            "evaluation_note": (
                "Ground truth missing; transformed output and usage are available, "
                "but ECE/MCE cannot be computed."
            )
        }

    before_samples = csa.build_prediction_samples(
        before_data,
        iou_thr,
        score_norm,
        default_score,
        density_thresholds,
        ambiguity_prior_map,
    )
    after_samples = csa.build_prediction_samples(
        after_data,
        iou_thr,
        score_norm if output_score_norm is None else output_score_norm,
        default_score,
        density_thresholds,
        ambiguity_prior_map,
    )
    return {
        "overall_before": csa.summarize_metrics(before_samples, ece_bins),
        "overall_after": csa.summarize_metrics(after_samples, ece_bins),
        "by_condition_before": summarize_by_condition(before_samples, ece_bins),
        "by_condition_after": summarize_by_condition(after_samples, ece_bins),
    }


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def save_json(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


def save_jsonl(path: str, data: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        for item in data:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal ConfDet condition-aware Beta calibration."
    )
    parser.add_argument("--mode", choices=["fit_apply", "apply_only"], default="fit_apply")
    parser.add_argument("--pred_jsonl", required=True)
    parser.add_argument("--model_json", default=None)
    parser.add_argument("--output_prefix", required=True)
    parser.add_argument("--iou_thr", type=float, default=0.5)
    parser.add_argument("--ambiguity_iou_thr", type=float, default=0.5)
    parser.add_argument("--score_norm", type=float, default=100.0)
    parser.add_argument("--default_score", type=float, default=csa.DEFAULT_SCORE)
    parser.add_argument("--density_thresholds", default="20,50")
    parser.add_argument("--min_ambiguity_support", type=int, default=20)
    parser.add_argument("--ece_bins", type=int, default=10)
    parser.add_argument(
        "--output_score_scale",
        choices=["original", "prob"],
        default="original",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = csa.load_jsonl(args.pred_jsonl)
    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    if args.mode == "fit_apply":
        if not has_ground_truth(data):
            raise ValueError("Fitting requires a gt object in every record (empty gt is allowed).")
        fit_data, eval_data, split_meta = split_fit_eval(
            data,
            FIT_RATIO,
            FIT_SPLIT_SEED,
        )
        if not fit_data or not eval_data:
            raise RuntimeError(
                "The 20%/80% image split produced an empty partition. "
                "Use at least two images."
            )

        density_thresholds = csa.parse_int_list(args.density_thresholds)
        ambiguity_prior = build_fixed_threshold_ambiguity_prior(
            fit_data,
            args.ambiguity_iou_thr,
            args.score_norm,
            args.default_score,
            args.min_ambiguity_support,
        )
        ambiguity_prior_map = ambiguity_prior.get("class_stats", {})
        fit_samples = csa.build_prediction_samples(
            fit_data,
            args.iou_thr,
            args.score_norm,
            args.default_score,
            density_thresholds,
            ambiguity_prior_map,
        )
        if not fit_samples:
            raise RuntimeError("No valid prediction samples found in the 20% fit split.")

        models, group_meta = fit_condition_models(fit_samples)
        transformed_data, usage = transform_data(
            eval_data,
            models,
            ambiguity_prior_map,
            density_thresholds,
            args.score_norm,
            args.default_score,
            args.output_score_scale,
        )

        output_jsonl = args.output_prefix + ".jsonl"
        model_json = args.output_prefix + ".model.json"
        summary_json = args.output_prefix + ".summary.json"
        save_jsonl(output_jsonl, transformed_data)

        model_payload = {
            "calibration_image_hashes": sorted({hashlib.sha256(image_key(item, i).encode("utf-8")).hexdigest() for i, item in enumerate(fit_data)}),
            "method": "conditioned_beta_direct",
            "formula": "sigmoid(a(c)*log(p)+b(c)*log(1-p)+d(c))",
            "note": (
                "No shrinkage, regularization, projection, blending, ranking lock, "
                "or hierarchical backoff is used. Unfitted conditions use identity."
            ),
            "config": {
                **split_meta,
                "iou_thr": args.iou_thr,
                "ambiguity_iou_thr": args.ambiguity_iou_thr,
                "score_norm": args.score_norm,
                "default_score": args.default_score,
                "density_thresholds": density_thresholds,
                "ambiguity_thresholds": list(AMBIGUITY_THRESHOLDS),
                "min_ambiguity_support": args.min_ambiguity_support,
                "ece_bins": args.ece_bins,
                "output_score_scale": args.output_score_scale,
            },
            "models": {
                group_id: model.to_dict()
                for group_id, model in sorted(models.items())
            },
            "group_meta": group_meta,
            "ambiguity_prior": ambiguity_prior,
        }
        save_json(model_json, model_payload)

        summary = {
            "mode": "fit_apply",
            "pred_jsonl": args.pred_jsonl,
            "output_jsonl": output_jsonl,
            "model_json": model_json,
            **split_meta,
            "num_fitted_condition_groups": int(len(models)),
            "num_total_condition_groups": int(len(group_meta)),
            "usage": usage,
        }
        summary.update(
            evaluate_before_after(
                eval_data,
                transformed_data,
                ambiguity_prior_map,
                density_thresholds,
                args.iou_thr,
                args.score_norm,
                args.default_score,
                args.ece_bins,
                output_score_norm=1.0 if args.output_score_scale == "prob" else args.score_norm,
            )
        )
        save_json(summary_json, summary)
    else:
        if not args.model_json:
            raise ValueError("--model_json is required in apply_only mode.")
        model_payload = load_json(args.model_json)
        seen = set(model_payload.get("calibration_image_hashes", []))
        incoming = {hashlib.sha256(image_key(item, i).encode("utf-8")).hexdigest() for i, item in enumerate(data)}
        if seen & incoming:
            raise ValueError("Input overlaps the calibration split; provide disjoint evaluation images.")
        config = model_payload["config"]
        models = {
            group_id: BetaCalibrator.from_dict(payload)
            for group_id, payload in model_payload.get("models", {}).items()
        }
        ambiguity_prior_map = model_payload.get("ambiguity_prior", {}).get(
            "class_stats",
            {},
        )
        density_thresholds = [int(value) for value in config["density_thresholds"]]
        score_norm = float(config["score_norm"])
        default_score = float(config["default_score"])
        iou_thr = float(config["iou_thr"])

        transformed_data, usage = transform_data(
            data,
            models,
            ambiguity_prior_map,
            density_thresholds,
            score_norm,
            default_score,
            args.output_score_scale,
        )
        output_jsonl = args.output_prefix + ".jsonl"
        summary_json = args.output_prefix + ".summary.json"
        save_jsonl(output_jsonl, transformed_data)
        summary = {
            "mode": "apply_only",
            "pred_jsonl": args.pred_jsonl,
            "output_jsonl": output_jsonl,
            "input_model_json": args.model_json,
            "usage": usage,
        }
        summary.update(
            evaluate_before_after(
                data,
                transformed_data,
                ambiguity_prior_map,
                density_thresholds,
                iou_thr,
                score_norm,
                default_score,
                args.ece_bins,
                output_score_norm=1.0 if args.output_score_scale == "prob" else score_norm,
            )
        )
        save_json(summary_json, summary)

    print("Saved:")
    print(f"  {output_jsonl}")
    print(f"  {summary_json}")
    if args.mode == "fit_apply":
        print(f"  {model_json}")
    if "overall_before" in summary and "overall_after" in summary:
        print("Overall metrics:")
        print(
            json.dumps(
                {
                    "before": summary["overall_before"],
                    "after": summary["overall_after"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
