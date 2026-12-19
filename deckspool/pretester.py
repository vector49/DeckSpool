# Copyright (c) 2026 Vignesh Rajan (vector49)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Headless Auto-Parameter Pre-Tester for DeckSpool.

Performs fast, stratified, low-resolution frame-burst probing of a video,
computes interpretable visual metrics, maps confident signals to safe bounded
extraction parameters, caches results by (video identity, duration, version),
and powers both the desktop GUI one-click Auto-Tune flow and the Back-End
Console benchmark comparison harness.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image

from deckspool.config import ExtractionConfig, PresenterMaskMode, SourceType
from deckspool.human_detector import HumanNarratorDetector
from deckspool.roi import PresenterDetector, detect_canvas_crop_box

logger = logging.getLogger(__name__)

# Bump this whenever heuristic thresholds or mapping rules change so stale
# cached recommendations are automatically invalidated.
PRETESTER_VERSION = "1.0.0"

# Minimum per-signal confidence required before modifying a parameter.
MIN_CONFIDENCE_TO_CHANGE = 0.55

# Explicit safe bounds and slider step sizes matching deckspool/gui.py.
# Tuple format: (min_value, max_value, step_size)
PARAM_BOUNDS: Dict[str, Tuple[float, float, float]] = {
    "sample_interval": (0.5, 5.0, 0.5),
    "similarity_threshold": (0.80, 0.99, 0.01),
    "debounce_settle_time": (1.0, 10.0, 0.5),
    "min_slide_duration": (1.0, 15.0, 0.5),
}

# Human-readable labels for diff tables.
PARAM_LABELS: Dict[str, str] = {
    "sample_interval": "Sample Interval",
    "similarity_threshold": "Similarity Threshold",
    "debounce_settle_time": "Debounce / Settle Time",
    "min_slide_duration": "Min Slide Duration",
    "mask_presenter": "Mask Presenter / PIP",
    "presenter_mode": "PIP Position",
    "ignore_chrome": "Ignore Player UI",
    "canvas_auto_crop": "Canvas Auto-Crop",
    "prune_global_duplicates": "Global Duplicate Truncation",
    "filter_narrator_frames": "Filter Narrator Frames",
}

DEFAULT_CACHE_PATH = os.path.join(
    os.path.expanduser("~"), ".deckspool", "pretest_cache.json"
)


# ==============================================================================
# Public Data Structures
# ==============================================================================

@dataclass
class ParamChange:
    """Single modified parameter entry returned by the pre-tester."""
    name: str
    old: Any
    new: Any
    reason: str
    confidence: float

    @property
    def label(self) -> str:
        return PARAM_LABELS.get(self.name, self.name)

    def format_value(self, value: Any) -> str:
        if isinstance(value, bool):
            return "On" if value else "Off"
        if isinstance(value, PresenterMaskMode):
            return value.value
        if self.name == "similarity_threshold":
            return f"{int(round(float(value) * 100))}%"
        if self.name in ("sample_interval", "debounce_settle_time", "min_slide_duration"):
            return f"{float(value):.1f}s"
        return str(value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "old": _serialize_value(self.old),
            "new": _serialize_value(self.new),
            "reason": self.reason,
            "confidence": round(float(self.confidence), 3),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParamChange":
        return cls(
            name=data["name"],
            old=_deserialize_value(data["name"], data["old"]),
            new=_deserialize_value(data["name"], data["new"]),
            reason=data.get("reason", ""),
            confidence=float(data.get("confidence", 0.0)),
        )


@dataclass
class PreTestResult:
    """Structured result consumed by both the desktop GUI and debug console."""
    profile: str
    confidence: str
    overall_confidence_score: float
    recommended_params: Dict[str, Any]
    changes: List[ParamChange] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    signal_confidences: Dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    elapsed_ms: int = 0
    pretester_version: str = PRETESTER_VERSION

    def has_changes_or_warnings(self) -> bool:
        return bool(self.changes or self.warnings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "confidence": self.confidence,
            "overall_confidence_score": round(float(self.overall_confidence_score), 3),
            "recommended_params": {
                k: _serialize_value(v) for k, v in self.recommended_params.items()
            },
            "changes": [c.to_dict() for c in self.changes],
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "signal_confidences": {
                k: round(float(v), 3) for k, v in self.signal_confidences.items()
            },
            "pretester_version": self.pretester_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], elapsed_ms: int = 0, cache_hit: bool = True) -> "PreTestResult":
        rec = {
            k: _deserialize_value(k, v)
            for k, v in data.get("recommended_params", {}).items()
        }
        return cls(
            profile=data.get("profile", "Standard Deck"),
            confidence=data.get("confidence", "Medium"),
            overall_confidence_score=float(data.get("overall_confidence_score", 0.5)),
            recommended_params=rec,
            changes=[ParamChange.from_dict(c) for c in data.get("changes", [])],
            warnings=list(data.get("warnings", [])),
            metrics=dict(data.get("metrics", {})),
            signal_confidences={
                k: float(v) for k, v in data.get("signal_confidences", {}).items()
            },
            cache_hit=cache_hit,
            elapsed_ms=elapsed_ms,
            pretester_version=data.get("pretester_version", PRETESTER_VERSION),
        )


@dataclass
class SampleWindow:
    """Short burst of downscaled frames captured at one stratified timestamp."""
    timestamp_sec: float
    frames_bgr: List[np.ndarray]
    frames_gray: List[np.ndarray]


@dataclass
class BenchmarkRow:
    """Side-by-side comparison record for Default vs. Auto-Tuned runs."""
    video_source: str
    profile: str
    confidence: str
    changed_params: str
    warnings: str
    default_slides: Optional[int]
    tuned_slides: Optional[int]
    pretest_sec: float
    default_extract_sec: Optional[float]
    tuned_extract_sec: Optional[float]
    total_tuned_sec: Optional[float]
    cache_hit: bool = False
    error: str = ""


# ==============================================================================
# Helpers: Serialization, Clamping & Caching
# ==============================================================================

def _serialize_value(value: Any) -> Any:
    if isinstance(value, PresenterMaskMode):
        return value.value
    if isinstance(value, tuple):
        return list(value)
    return value


def _deserialize_value(key: str, value: Any) -> Any:
    if key == "presenter_mode" and isinstance(value, str):
        for mode in PresenterMaskMode:
            if mode.value == value or mode.name == value:
                return mode
        return PresenterMaskMode.AUTO
    if key == "custom_roi_box" and isinstance(value, list):
        return tuple(float(x) for x in value)
    return value


def clamp_param(name: str, value: Any) -> Any:
    """Clamps a numeric parameter to safe min/max bounds and snaps to its step."""
    if name not in PARAM_BOUNDS:
        return value
    lo, hi, step = PARAM_BOUNDS[name]
    clamped = max(lo, min(hi, float(value)))
    snapped = round(round((clamped - lo) / step) * step + lo, 4)
    return max(lo, min(hi, snapped))


def get_default_params() -> Dict[str, Any]:
    """Returns DeckSpool's default PDF-affecting parameters as a plain dict."""
    cfg = ExtractionConfig()
    return {
        "sample_interval": cfg.sample_interval,
        "similarity_threshold": cfg.similarity_threshold,
        "debounce_settle_time": cfg.debounce_settle_time,
        "min_slide_duration": cfg.min_slide_duration,
        "mask_presenter": cfg.mask_presenter,
        "presenter_mode": cfg.presenter_mode,
        "custom_roi_box": cfg.custom_roi_box,
        "ignore_chrome": cfg.ignore_chrome,
        "canvas_auto_crop": cfg.canvas_auto_crop,
        "prune_global_duplicates": cfg.prune_global_duplicates,
        "filter_narrator_frames": cfg.filter_narrator_frames,
    }


def compute_video_identity(video_source: str) -> str:
    """Computes a stable cache identity for a local file or video URL."""
    if not video_source:
        return "empty"
    if os.path.isfile(video_source):
        stat = os.stat(video_source)
        h = hashlib.sha256()
        h.update(str(stat.st_size).encode("utf-8"))
        h.update(str(int(stat.st_mtime)).encode("utf-8"))
        try:
            with open(video_source, "rb") as f:
                h.update(f.read(65536))
                if stat.st_size > 131072:
                    f.seek(-65536, os.SEEK_END)
                    h.update(f.read(65536))
        except OSError:
            h.update(os.path.abspath(video_source).encode("utf-8"))
        return h.hexdigest()[:24]
    return hashlib.sha256(video_source.strip().encode("utf-8")).hexdigest()[:24]


def build_cache_key(video_id: str, duration_sec: float, version: str = PRETESTER_VERSION) -> str:
    return f"{video_id}|{round(float(duration_sec), 1)}|{version}"


def _load_cache(cache_path: str) -> Dict[str, Any]:
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.debug(f"Could not read pre-test cache {cache_path}: {exc}")
        return {}


def _save_cache(cache_path: str, cache: Dict[str, Any]) -> None:
    if not cache_path:
        return
    try:
        parent = os.path.dirname(os.path.abspath(cache_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception as exc:
        logger.debug(f"Could not write pre-test cache {cache_path}: {exc}")


def _params_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-4
        except (TypeError, ValueError):
            return False
    return a == b


def _normalize_box_to_mode(box: Tuple[float, float, float, float]) -> PresenterMaskMode:
    """Maps a normalized detected box (x, y, w, h) to the best PresenterMaskMode."""
    bx, by, bw, bh = box
    cx = bx + bw / 2.0
    cy = by + bh / 2.0

    # Full-height 50/50 splits
    if bw >= 0.45 and bh >= 0.90:
        return PresenterMaskMode.SPLIT_RIGHT_50 if cx >= 0.50 else PresenterMaskMode.SPLIT_LEFT_50

    # Narrow right sidebar or right-hand corner
    if cx >= 0.50:
        if bh >= 0.85:
            return PresenterMaskMode.AUTO
        return PresenterMaskMode.TOP_RIGHT if cy < 0.50 else PresenterMaskMode.BOTTOM_RIGHT

    # Left-hand corner
    return PresenterMaskMode.TOP_LEFT if cy < 0.50 else PresenterMaskMode.BOTTOM_LEFT


# ==============================================================================
# Stratified Low-Resolution Video Probing
# ==============================================================================

def _downscale_frame(frame_bgr: np.ndarray, target_height: int = 360) -> Tuple[np.ndarray, np.ndarray]:
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return frame_bgr, frame_bgr
    if h > target_height:
        new_w = max(1, int(w * (target_height / float(h))))
        small_bgr = cv2.resize(frame_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)
    else:
        small_bgr = frame_bgr
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    return small_bgr, gray


def probe_video_windows(
    video_path: str,
    num_windows: int = 24,
    burst_frames: int = 3,
    burst_gap_sec: float = 0.4,
    target_height: int = 360,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[SampleWindow], Dict[str, Any]]:
    """Samples stratified low-res frame bursts across a video, skipping intro/outro 5%."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video for pre-test probe: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = (total_frames / fps) if total_frames > 0 else 0.0

        if total_frames <= 0:
            raise ValueError("Video reported zero frames.")

        # Skip first and last ~5% to avoid intros/outros.
        start_sec = duration_sec * 0.05
        end_sec = duration_sec * 0.95
        if end_sec <= start_sec:
            start_sec = 0.0
            end_sec = duration_sec

        # Adaptive window count for very short clips.
        eff_windows = max(4, min(num_windows, int(max(4, duration_sec / 2.0))))
        timestamps = np.linspace(start_sec, end_sec, eff_windows)
        gap_frames = max(1, int(round(burst_gap_sec * fps)))

        windows: List[SampleWindow] = []
        for idx, ts in enumerate(timestamps):
            if progress_callback:
                pct = idx / float(max(1, len(timestamps)))
                progress_callback(pct, f"Probing window {idx + 1}/{len(timestamps)}...")

            base_frame_idx = min(max(0, int(round(ts * fps))), max(0, total_frames - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, base_frame_idx)

            bgr_list: List[np.ndarray] = []
            gray_list: List[np.ndarray] = []

            for b_idx in range(burst_frames):
                if b_idx > 0:
                    for _ in range(gap_frames - 1):
                        if not cap.grab():
                            break
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                small_bgr, gray = _downscale_frame(frame, target_height=target_height)
                bgr_list.append(small_bgr)
                gray_list.append(gray)

            if bgr_list:
                windows.append(SampleWindow(timestamp_sec=float(ts), frames_bgr=bgr_list, frames_gray=gray_list))

        if progress_callback:
            progress_callback(1.0, "Analyzing probe metrics...")

        meta = {
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "width": orig_w,
            "height": orig_h,
            "duration_sec": round(duration_sec, 2),
            "windows_sampled": len(windows),
        }
        return windows, meta
    finally:
        cap.release()


# ==============================================================================
# Signal Extraction from Sampled Windows
# ==============================================================================

def _estimate_flat_region_noise(gray: np.ndarray) -> float:
    """Estimates high-frequency sensor/codec noise in flat patches of a grayscale frame."""
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    blur = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    local_grad = cv2.absdiff(gray.astype(np.float32), blur)
    flat_mask = local_grad < 4.0
    flat_count = int(np.count_nonzero(flat_mask))
    if flat_count < 200:
        return float(np.median(np.abs(lap)))
    return float(np.std(lap[flat_mask]))


def _measure_border_crop_ratio(frames_bgr: List[np.ndarray]) -> Tuple[float, bool, Optional[Tuple[int, int, int, int]]]:
    """Detects consistent black letterbox/pillarbox borders across sampled frames."""
    if not frames_bgr:
        return 0.0, False, None
    crop_box = detect_canvas_crop_box(frames_bgr, threshold=18)
    if crop_box is None:
        return 0.0, False, None
    h, w = frames_bgr[0].shape[:2]
    total_area = float(max(1, w * h))
    x1, y1, x2, y2 = crop_box
    crop_area = float(max(1, (x2 - x1) * (y2 - y1)))
    removed_ratio = max(0.0, 1.0 - (crop_area / total_area))
    return removed_ratio, removed_ratio >= 0.06, crop_box


def compute_probe_metrics(
    windows: List[SampleWindow],
    meta: Dict[str, Any],
    human_detector: Optional[HumanNarratorDetector] = None,
) -> Dict[str, Any]:
    """Extracts raw visual characteristics from stratified burst windows."""
    if not windows:
        return {
            "duration_sec": float(meta.get("duration_sec", 0.0)),
            "width": int(meta.get("width", 0)),
            "height": int(meta.get("height", 0)),
            "windows_sampled": 0,
        }

    presenter_detector = PresenterDetector()
    if human_detector is None:
        human_detector = HumanNarratorDetector()

    lead_bgrs: List[np.ndarray] = []
    lead_grays: List[np.ndarray] = []
    luminances: List[float] = []
    noise_estimates: List[float] = []
    narrator_hits = 0
    gallery_hits = 0
    global_motion_scores: List[float] = []
    partial_change_hits = 0
    burst_pairs = 0
    static_plateaus = 0
    transition_jumps = 0
    prev_lead_hash = None
    prev_lead_gray = None

    # Split-half tracking for hybrid / mid-video format switches.
    half_idx = max(1, len(windows) // 2)
    early_lums: List[float] = []
    late_lums: List[float] = []
    early_narrator = 0
    late_narrator = 0

    for w_idx, win in enumerate(windows):
        lead_bgr = win.frames_bgr[0]
        lead_gray = win.frames_gray[0]
        lead_bgrs.append(lead_bgr)
        lead_grays.append(lead_gray)

        lum = float(np.median(lead_gray))
        luminances.append(lum)
        if w_idx < half_idx:
            early_lums.append(lum)
        else:
            late_lums.append(lum)

        noise_estimates.append(_estimate_flat_region_noise(lead_gray))

        # Face / cutaway / gallery detection
        faces = human_detector.get_detected_faces(lead_bgr)
        is_narrator, reason = human_detector.is_narrator_frame(lead_bgr, detected_faces=faces)
        if is_narrator:
            narrator_hits += 1
            if w_idx < half_idx:
                early_narrator += 1
            else:
                late_narrator += 1
            if "gallery" in reason.lower():
                gallery_hits += 1

        # Update presenter motion detector across burst frames
        for g in win.frames_gray:
            presenter_detector.update(g, detected_faces=faces if not is_narrator else None)

        # Intra-burst change analysis (static plateau vs partial build vs global motion)
        if len(win.frames_gray) >= 2:
            for j in range(len(win.frames_gray) - 1):
                g1 = win.frames_gray[j]
                g2 = win.frames_gray[j + 1]
                diff = cv2.absdiff(g1, g2)
                mean_diff = float(np.mean(diff))
                changed_frac = float(np.count_nonzero(diff > 20)) / float(max(1, diff.size))
                global_motion_scores.append(mean_diff)
                burst_pairs += 1

                if changed_frac < 0.015:
                    static_plateaus += 1
                elif 0.015 <= changed_frac <= 0.20:
                    partial_change_hits += 1

        # Inter-window jump pace (dHash distance between consecutive windows)
        curr_hash = imagehash.dhash(Image.fromarray(lead_gray))
        if prev_lead_hash is not None and prev_lead_gray is not None:
            dist = int(curr_hash - prev_lead_hash)
            if dist >= 10:
                transition_jumps += 1
        prev_lead_hash = curr_hash
        prev_lead_gray = lead_gray

    n_win = float(max(1, len(windows)))
    n_pairs = float(max(1, burst_pairs))
    n_transitions = float(max(1, len(windows) - 1))

    border_removed_ratio, has_border_crop, crop_box = _measure_border_crop_ratio(lead_bgrs)
    detected_box = presenter_detector.detected_box
    presenter_mode = _normalize_box_to_mode(detected_box) if detected_box else None

    # Hybrid layout check: large luminance shift or sharp cutaway concentration in one half
    early_lum_med = float(np.median(early_lums)) if early_lums else 0.0
    late_lum_med = float(np.median(late_lums)) if late_lums else 0.0
    early_narr_rate = early_narrator / float(max(1, half_idx))
    late_narr_rate = late_narrator / float(max(1, len(windows) - half_idx))
    hybrid_layout = (
        abs(early_lum_med - late_lum_med) >= 55.0
        or abs(early_narr_rate - late_narr_rate) >= 0.45
    )

    return {
        "duration_sec": float(meta.get("duration_sec", 0.0)),
        "width": int(meta.get("width", 0)),
        "height": int(meta.get("height", 0)),
        "windows_sampled": len(windows),
        "median_luminance": round(float(np.median(luminances)), 2),
        "luminance_iqr": round(float(np.percentile(luminances, 75) - np.percentile(luminances, 25)), 2),
        "noise_estimate": round(float(np.median(noise_estimates)), 2),
        "narrator_rate": round(narrator_hits / n_win, 3),
        "gallery_rate": round(gallery_hits / n_win, 3),
        "border_removed_ratio": round(border_removed_ratio, 3),
        "has_border_crop": bool(has_border_crop),
        "detected_crop_box": list(crop_box) if crop_box else None,
        "detected_pip_box": list(detected_box) if detected_box else None,
        "detected_pip_mode": presenter_mode.value if presenter_mode else None,
        "mean_burst_motion": round(float(np.mean(global_motion_scores)) if global_motion_scores else 0.0, 2),
        "static_plateau_rate": round(static_plateaus / n_pairs, 3),
        "partial_frame_change_rate": round(partial_change_hits / n_pairs, 3),
        "jump_pace_rate": round(transition_jumps / n_transitions, 3),
        "hybrid_layout_detected": bool(hybrid_layout),
    }


# ==============================================================================
# Pure Heuristic Mapping: Metrics -> PreTestResult
# ==============================================================================

def _confidence_label(score: float) -> str:
    if score >= 0.78:
        return "High"
    if score >= 0.55:
        return "Medium"
    return "Low"


def _record_change(
    changes: List[ParamChange],
    recommended: Dict[str, Any],
    name: str,
    old_val: Any,
    new_val: Any,
    reason: str,
    confidence: float,
) -> None:
    """Clamps, checks confidence threshold, and records a diff entry if changed."""
    if confidence < MIN_CONFIDENCE_TO_CHANGE:
        return
    bounded = clamp_param(name, new_val)
    if _params_equal(old_val, bounded):
        return
    recommended[name] = bounded
    changes.append(ParamChange(
        name=name,
        old=old_val,
        new=bounded,
        reason=reason,
        confidence=confidence,
    ))


def recommend_parameters(
    metrics: Dict[str, Any],
    current_params: Dict[str, Any],
    *,
    elapsed_ms: int = 0,
    cache_hit: bool = False,
) -> PreTestResult:
    """Maps raw probe metrics deterministically to bounded parameter recommendations.

    Low-confidence signals leave the corresponding parameter untouched from
    ``current_params``. All numeric outputs are clamped to ``PARAM_BOUNDS``.
    """
    recommended = dict(get_default_params())
    recommended.update(current_params)

    changes: List[ParamChange] = []
    warnings: List[str] = []
    signal_confidences: Dict[str, float] = {}
    traits: List[str] = []

    windows_sampled = int(metrics.get("windows_sampled", 0))
    if windows_sampled < 3:
        warnings.append("Insufficient sample windows — keeping current parameters.")
        return PreTestResult(
            profile="Unknown / Insufficient Sample",
            confidence="Low",
            overall_confidence_score=0.2,
            recommended_params=recommended,
            changes=[],
            warnings=warnings,
            metrics=dict(metrics),
            signal_confidences={"sample_coverage": 0.2},
            cache_hit=cache_hit,
            elapsed_ms=elapsed_ms,
        )

    median_lum = float(metrics.get("median_luminance", 180.0))
    noise = float(metrics.get("noise_estimate", 0.0))
    height = int(metrics.get("height", 1080) or 1080)
    narrator_rate = float(metrics.get("narrator_rate", 0.0))
    gallery_rate = float(metrics.get("gallery_rate", 0.0))
    border_removed = float(metrics.get("border_removed_ratio", 0.0))
    has_border_crop = bool(metrics.get("has_border_crop", False))
    pip_box = metrics.get("detected_pip_box")
    pip_mode_val = metrics.get("detected_pip_mode")
    static_rate = float(metrics.get("static_plateau_rate", 1.0))
    partial_rate = float(metrics.get("partial_frame_change_rate", 0.0))
    jump_rate = float(metrics.get("jump_pace_rate", 0.5))
    mean_motion = float(metrics.get("mean_burst_motion", 0.0))
    hybrid = bool(metrics.get("hybrid_layout_detected", False))

    # 1. Continuous Animation / Chalkboard Detection (warn conservatively)
    is_continuous_motion = static_rate < 0.25 and mean_motion >= 8.0
    if is_continuous_motion:
        warnings.append(
            "Continuous animation or chalkboard-style motion detected — review extracted slides carefully."
        )
        traits.append("Continuous Motion")
        signal_confidences["motion_stability"] = 0.45
    else:
        signal_confidences["motion_stability"] = 0.85

    # 2. Hybrid / Mid-Video Format Switch Warning
    if hybrid:
        warnings.append(
            "Mixed layout detected across the video timeline — a single global setting may miss mid-video switches."
        )
        traits.append("Hybrid Layout")

    # 3. Corner Presenter / PiP / Sidebar Masking
    if pip_box is not None and pip_mode_val:
        pip_conf = 0.88 if not is_continuous_motion else 0.50
        signal_confidences["presenter_pip"] = pip_conf
        if pip_conf >= MIN_CONFIDENCE_TO_CHANGE:
            traits.append("Corner PiP")
            target_mode = _deserialize_value("presenter_mode", pip_mode_val)
            _record_change(
                changes, recommended, "mask_presenter",
                recommended["mask_presenter"], True,
                f"Persistent motion detected in {target_mode.value} region",
                pip_conf,
            )
            _record_change(
                changes, recommended, "presenter_mode",
                recommended["presenter_mode"], target_mode,
                f"Targeted detected presenter overlay ({target_mode.value})",
                pip_conf,
            )
    else:
        signal_confidences["presenter_pip"] = 0.80

    # 4. Full-Frame Camera Cutaways & Conference Galleries
    if narrator_rate >= 0.15 or gallery_rate >= 0.10:
        cut_conf = min(0.95, 0.60 + narrator_rate * 0.5)
        signal_confidences["narrator_cutaways"] = cut_conf
        traits.append("Webinar" if gallery_rate >= 0.10 else "Speaker Cutaways")
        _record_change(
            changes, recommended, "filter_narrator_frames",
            recommended["filter_narrator_frames"], True,
            f"Speaker cutaways detected in ~{int(round(narrator_rate * 100))}% of sampled windows",
            cut_conf,
        )
        if narrator_rate >= 0.25 and not is_continuous_motion:
            _record_change(
                changes, recommended, "min_slide_duration",
                recommended["min_slide_duration"],
                max(recommended["min_slide_duration"], 3.0),
                "Raised minimum duration to ignore brief camera cutaways",
                cut_conf,
            )
    else:
        signal_confidences["narrator_cutaways"] = 0.80

    # 5. Dark-Mode Slides (luminance distribution)
    is_dark_mode = median_lum < 75.0
    if is_dark_mode:
        dark_conf = 0.88 if median_lum < 55.0 else 0.72
        signal_confidences["luminance"] = dark_conf
        traits.append("Dark Mode")
        if has_border_crop and border_removed < 0.15:
            # Avoid clipping dark slide edges with aggressive border cropping.
            _record_change(
                changes, recommended, "canvas_auto_crop",
                recommended["canvas_auto_crop"], False,
                "Disabled auto-crop to protect dark-mode slide edges",
                dark_conf,
            )
    else:
        signal_confidences["luminance"] = 0.85

    # 6. Pillarbox / Letterbox Canvas Auto-Crop (e.g., 4:3 in 16:9)
    if has_border_crop and border_removed >= 0.10:
        # High confidence when borders remove a meaningful area (4:3 pillarbox removes ~25%)
        crop_conf = 0.90 if border_removed >= 0.18 else 0.72
        signal_confidences["border_crop"] = crop_conf
        if not is_dark_mode or border_removed >= 0.20:
            traits.append("Letterbox / 4:3")
            _record_change(
                changes, recommended, "canvas_auto_crop",
                recommended["canvas_auto_crop"], True,
                f"Consistent borders detected (~{int(round(border_removed * 100))}% of canvas)",
                crop_conf,
            )
    else:
        signal_confidences["border_crop"] = 0.80

    # 7. Slide Transition Pace (fast-cut micro-lecture vs. slow keynote)
    if not is_continuous_motion:
        if jump_rate >= 0.70:
            pace_conf = 0.82
            signal_confidences["slide_pace"] = pace_conf
            traits.append("Fast-Cut")
            _record_change(
                changes, recommended, "sample_interval",
                recommended["sample_interval"], 0.5,
                "Rapid slide transitions detected — faster sampling prevents missed slides",
                pace_conf,
            )
            _record_change(
                changes, recommended, "debounce_settle_time",
                recommended["debounce_settle_time"],
                min(recommended["debounce_settle_time"], 1.0),
                "Shortened settle time for rapid slide pacing",
                pace_conf,
            )
            _record_change(
                changes, recommended, "min_slide_duration",
                recommended["min_slide_duration"],
                min(recommended["min_slide_duration"], 1.5),
                "Lowered minimum duration to retain short slides",
                pace_conf,
            )
        elif jump_rate <= 0.20 and static_rate >= 0.70:
            pace_conf = 0.76
            signal_confidences["slide_pace"] = pace_conf
            traits.append("Slow Keynote")
            _record_change(
                changes, recommended, "sample_interval",
                recommended["sample_interval"], 2.0,
                "Slow slide cadence detected — wider sampling speeds up extraction",
                pace_conf,
            )
        else:
            signal_confidences["slide_pace"] = 0.78

    # 8. Progressive Partial-Frame Builds / Bullet Reveals
    if partial_rate >= 0.25 and not is_continuous_motion:
        build_conf = min(0.90, 0.58 + partial_rate * 0.6)
        signal_confidences["progressive_builds"] = build_conf
        traits.append("Progressive Builds")
        _record_change(
            changes, recommended, "debounce_settle_time",
            recommended["debounce_settle_time"],
            max(recommended["debounce_settle_time"], 3.5),
            f"Partial-frame bullet reveals in ~{int(round(partial_rate * 100))}% of bursts",
            build_conf,
        )
        _record_change(
            changes, recommended, "prune_global_duplicates",
            recommended["prune_global_duplicates"], True,
            "Ensured global deduplication collapses incremental reveals",
            build_conf,
        )

    # 9. Low-Resolution / Noisy Footage
    is_low_res = 0 < height <= 480
    is_noisy = noise >= 12.0
    if is_low_res or is_noisy:
        noise_conf = 0.80 if (is_low_res and is_noisy) else 0.68
        signal_confidences["noise_quality"] = noise_conf
        traits.append("Low-Res / Noisy")
        target_ssim = 0.87 if (is_low_res and is_noisy) else 0.89
        _record_change(
            changes, recommended, "similarity_threshold",
            recommended["similarity_threshold"],
            min(recommended["similarity_threshold"], target_ssim),
            "Relaxed SSIM threshold to prevent noise-triggered duplicate slides",
            noise_conf,
        )
    elif is_dark_mode and not is_continuous_motion:
        # Slightly relax SSIM on dark-mode coding talks to avoid cursor/contrast noise
        _record_change(
            changes, recommended, "similarity_threshold",
            recommended["similarity_threshold"],
            min(recommended["similarity_threshold"], 0.90),
            "Adjusted SSIM sensitivity slightly for dark-mode slide contrast",
            0.70,
        )

    # Final safety clamp pass on all numeric parameters
    for key in PARAM_BOUNDS:
        if key in recommended:
            recommended[key] = clamp_param(key, recommended[key])

    overall_score = (
        float(np.mean(list(signal_confidences.values())))
        if signal_confidences else 0.5
    )
    if warnings and overall_score > 0.70 and is_continuous_motion:
        overall_score = 0.48

    profile = " · ".join(traits) if traits else "Clean Slide Deck"

    return PreTestResult(
        profile=profile,
        confidence=_confidence_label(overall_score),
        overall_confidence_score=round(overall_score, 3),
        recommended_params=recommended,
        changes=changes,
        warnings=warnings,
        metrics=dict(metrics),
        signal_confidences=signal_confidences,
        cache_hit=cache_hit,
        elapsed_ms=elapsed_ms,
    )


# ==============================================================================
# High-Level Headless Entry Point
# ==============================================================================

def analyze_video(
    video_source: str,
    current_params: Optional[Dict[str, Any]] = None,
    *,
    use_cache: bool = True,
    cache_path: Optional[str] = None,
    num_windows: int = 24,
    burst_frames: int = 3,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    metrics_override: Optional[Dict[str, Any]] = None,
    duration_sec_override: Optional[float] = None,
) -> PreTestResult:
    """Analyzes a video and returns recommended bounded parameters.

    Never raises decode/probe errors to UI callers; falls back gracefully to
    ``current_params`` with an explanatory warning.
    """
    t0 = time.perf_counter()
    base_params = dict(get_default_params())
    if current_params:
        base_params.update(current_params)

    resolved_cache = cache_path if cache_path is not None else DEFAULT_CACHE_PATH

    try:
        # Synthetic/deterministic testing path (no video file decode required)
        if metrics_override is not None:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return recommend_parameters(metrics_override, base_params, elapsed_ms=elapsed_ms)

        if not video_source or not os.path.isfile(video_source):
            return PreTestResult(
                profile="Unavailable",
                confidence="Low",
                overall_confidence_score=0.0,
                recommended_params=base_params,
                changes=[],
                warnings=[f"Video file could not be accessed for pre-testing: {video_source}"],
                metrics={},
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        # Quick metadata lookup for cache keying before decoding bursts
        duration_sec = duration_sec_override
        if duration_sec is None:
            cap = cv2.VideoCapture(video_source)
            try:
                if cap.isOpened():
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    duration_sec = (frames / fps) if fps > 0 and frames > 0 else 0.0
                else:
                    raise ValueError(f"Could not open video file: {video_source}")
            finally:
                cap.release()

        video_id = compute_video_identity(video_source)
        cache_key = build_cache_key(video_id, duration_sec, PRETESTER_VERSION)

        if use_cache:
            cache = _load_cache(resolved_cache)
            entry = cache.get(cache_key)
            if isinstance(entry, dict) and entry.get("pretester_version") == PRETESTER_VERSION:
                cached_result = PreTestResult.from_dict(
                    entry,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    cache_hit=True,
                )
                # Re-diff against caller's *current* params so the dialog always
                # reflects the live GUI state rather than a prior run's baseline.
                recomputed = recommend_parameters(
                    cached_result.metrics,
                    base_params,
                    elapsed_ms=cached_result.elapsed_ms,
                    cache_hit=True,
                )
                return recomputed

        windows, meta = probe_video_windows(
            video_source,
            num_windows=num_windows,
            burst_frames=burst_frames,
            progress_callback=progress_callback,
        )
        metrics = compute_probe_metrics(windows, meta)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        result = recommend_parameters(metrics, base_params, elapsed_ms=elapsed_ms, cache_hit=False)

        if use_cache:
            cache = _load_cache(resolved_cache)
            cache[cache_key] = result.to_dict()
            _save_cache(resolved_cache, cache)

        return result

    except Exception as exc:
        logger.warning(f"Pre-test failed for {video_source}: {exc}")
        return PreTestResult(
            profile="Fallback (Probe Error)",
            confidence="Low",
            overall_confidence_score=0.0,
            recommended_params=base_params,
            changes=[],
            warnings=[f"Pre-test could not analyze video ({exc}). Keeping current parameters."],
            metrics={},
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )


# ==============================================================================
# Benchmark Suite Manifest & Comparison Harness
# ==============================================================================

def load_benchmark_manifest(manifest_path: str) -> List[str]:
    """Loads benchmark video paths or URLs from .docx, .json, .csv, or .txt."""
    if not manifest_path or not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")

    ext = os.path.splitext(manifest_path)[1].lower()
    entries: List[str] = []

    if ext == ".json":
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item.strip():
                    entries.append(item.strip())
                elif isinstance(item, dict):
                    val = item.get("path") or item.get("url") or item.get("source")
                    if val:
                        entries.append(str(val).strip())
    elif ext == ".csv":
        with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                val = row.get("path") or row.get("url") or row.get("source") or row.get("video")
                if val and val.strip():
                    entries.append(val.strip())
    elif ext == ".docx":
        # Extract URLs and local video paths using stdlib zipfile + XML.
        with zipfile.ZipFile(manifest_path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        text = " ".join(elem.text or "" for elem in root.iter())
        for url in re.findall(r"https?://[^\s<>\"')]+", text):
            cleaned = url.rstrip(".,;:")
            if cleaned not in entries:
                entries.append(cleaned)
    else:
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    entries.append(s)

    return entries


def format_benchmark_markdown(rows: List[BenchmarkRow]) -> str:
    """Formats benchmark comparison rows as a Markdown table."""
    lines = [
        "| Video | Profile | Confidence | Changed Params | Warnings | Default Slides | Auto-Tuned Slides | Pre-Test (s) | Default Extract (s) | Tuned Extract (s) | Total Tuned (s) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = os.path.basename(r.video_source) if os.path.sep in r.video_source or "/" in r.video_source else r.video_source
        def _fmt_opt(val):
            return "-" if val is None else (f"{val:.2f}" if isinstance(val, float) else str(val))
        lines.append(
            f"| {name} | {r.profile} | {r.confidence} | {r.changed_params or 'None'} | "
            f"{r.warnings or r.error or 'None'} | {_fmt_opt(r.default_slides)} | "
            f"{_fmt_opt(r.tuned_slides)} | {r.pretest_sec:.2f} | "
            f"{_fmt_opt(r.default_extract_sec)} | {_fmt_opt(r.tuned_extract_sec)} | "
            f"{_fmt_opt(r.total_tuned_sec)} |"
        )
    return "\n".join(lines) + "\n"


def export_benchmark_report(rows: List[BenchmarkRow], output_path: str) -> str:
    """Exports benchmark comparison rows to CSV or Markdown based on extension."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    if output_path.lower().endswith(".csv"):
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "video_source", "profile", "confidence", "changed_params", "warnings",
                "default_slides", "tuned_slides", "pretest_sec",
                "default_extract_sec", "tuned_extract_sec", "total_tuned_sec",
                "cache_hit", "error",
            ])
            writer.writeheader()
            for r in rows:
                writer.writerow(asdict(r))
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(format_benchmark_markdown(rows))

    return os.path.abspath(output_path)


def _run_headless_extraction(video_path: str, params: Dict[str, Any]) -> Tuple[int, float]:
    """Runs slide detection (without PDF writing) for benchmark comparison."""
    from deckspool.detector import SlideDetector
    from deckspool.deduplicator import deduplicate_slides_list

    t0 = time.perf_counter()
    cfg = ExtractionConfig(
        source_type=SourceType.LOCAL_FILE,
        input_source=video_path,
        output_path="",
        **{k: v for k, v in params.items() if hasattr(ExtractionConfig, k)},
    )
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video for benchmark: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_step = max(1, int(round(cfg.sample_interval * fps)))
        detector = SlideDetector(cfg)
        idx = 0
        while idx < total_frames:
            if idx == 0:
                ret, frame = cap.read()
            elif frame_step <= 120:
                ok = True
                for _ in range(frame_step - 1):
                    if not cap.grab():
                        ok = False
                        break
                ret, frame = cap.read() if ok else (False, None)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
            if not ret or frame is None:
                break
            detector.process_frame(
                timestamp=idx / fps,
                frame_bgr=frame,
                is_last_frame=(idx + frame_step >= total_frames),
            )
            idx += frame_step
    finally:
        cap.release()

    slides = detector.committed_slides
    if slides and (cfg.prune_global_duplicates or cfg.filter_narrator_frames):
        slides, _ = deduplicate_slides_list(
            slides,
            cfg.similarity_threshold,
            filter_narrator_frames=cfg.filter_narrator_frames,
        )
    return len(slides), time.perf_counter() - t0


def run_benchmark_suite(
    video_sources: List[str],
    default_params: Optional[Dict[str, Any]] = None,
    *,
    output_report_path: Optional[str] = None,
    extractor_fn: Optional[Callable[[str, Dict[str, Any]], Tuple[int, float]]] = None,
    pretest_fn: Optional[Callable[[str, Dict[str, Any]], PreTestResult]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[BenchmarkRow]:
    """Runs Default vs. Auto-Tuned comparisons across a list of benchmark videos."""
    base_params = dict(get_default_params())
    if default_params:
        base_params.update(default_params)

    do_extract = extractor_fn or _run_headless_extraction
    do_pretest = pretest_fn or (lambda src, p: analyze_video(src, p))
    rows: List[BenchmarkRow] = []

    for i, src in enumerate(video_sources, start=1):
        if log_fn:
            log_fn(f"[Benchmark {i}/{len(video_sources)}] Evaluating: {src}")

        try:
            pre = do_pretest(src, base_params)
            pretest_sec = pre.elapsed_ms / 1000.0
            diff_str = "; ".join(
                f"{c.label}: {c.format_value(c.old)} -> {c.format_value(c.new)}"
                for c in pre.changes
            )
            warn_str = "; ".join(pre.warnings)

            def_slides: Optional[int] = None
            tuned_slides: Optional[int] = None
            def_sec: Optional[float] = None
            tuned_sec: Optional[float] = None
            err = ""

            if os.path.isfile(src):
                def_slides, def_sec = do_extract(src, base_params)
                tuned_slides, tuned_sec = do_extract(src, pre.recommended_params)
            else:
                err = "Skipped extraction (non-local or missing file)"

            row = BenchmarkRow(
                video_source=src,
                profile=pre.profile,
                confidence=pre.confidence,
                changed_params=diff_str,
                warnings=warn_str,
                default_slides=def_slides,
                tuned_slides=tuned_slides,
                pretest_sec=round(pretest_sec, 3),
                default_extract_sec=round(def_sec, 3) if def_sec is not None else None,
                tuned_extract_sec=round(tuned_sec, 3) if tuned_sec is not None else None,
                total_tuned_sec=round(pretest_sec + tuned_sec, 3) if tuned_sec is not None else None,
                cache_hit=pre.cache_hit,
                error=err,
            )
        except Exception as exc:
            row = BenchmarkRow(
                video_source=src,
                profile="Error",
                confidence="Low",
                changed_params="",
                warnings="",
                default_slides=None,
                tuned_slides=None,
                pretest_sec=0.0,
                default_extract_sec=None,
                tuned_extract_sec=None,
                total_tuned_sec=None,
                error=str(exc),
            )

        rows.append(row)
        if log_fn:
            log_fn(
                f"  -> Profile={row.profile} ({row.confidence}) | "
                f"Slides={row.default_slides} -> {row.tuned_slides} | "
                f"PreTest={row.pretest_sec:.2f}s | Changes=[{row.changed_params or 'None'}]"
            )

    if output_report_path:
        saved = export_benchmark_report(rows, output_report_path)
        if log_fn:
            log_fn(f"[Benchmark] Report exported to: {saved}")

    return rows
