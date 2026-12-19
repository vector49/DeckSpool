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

"""Unit tests for the headless DeckSpool auto-parameter pre-tester."""

import json
import os
import tempfile
import unittest

from deckspool.config import PresenterMaskMode
from deckspool.pretester import (
    PARAM_BOUNDS,
    PRETESTER_VERSION,
    PreTestResult,
    analyze_video,
    build_cache_key,
    clamp_param,
    compute_video_identity,
    export_benchmark_report,
    format_benchmark_markdown,
    get_default_params,
    recommend_parameters,
    run_benchmark_suite,
)


def _baseline_metrics(**overrides):
    metrics = {
        "duration_sec": 300.0,
        "width": 1920,
        "height": 1080,
        "windows_sampled": 24,
        "median_luminance": 210.0,
        "luminance_iqr": 12.0,
        "noise_estimate": 2.5,
        "narrator_rate": 0.0,
        "gallery_rate": 0.0,
        "border_removed_ratio": 0.0,
        "has_border_crop": False,
        "detected_crop_box": None,
        "detected_pip_box": None,
        "detected_pip_mode": None,
        "mean_burst_motion": 0.5,
        "static_plateau_rate": 0.9,
        "partial_frame_change_rate": 0.05,
        "jump_pace_rate": 0.45,
        "hybrid_layout_detected": False,
    }
    metrics.update(overrides)
    return metrics


class TestPreTesterHeuristics(unittest.TestCase):
    def test_clean_deck_triggers_no_changes_or_warnings(self):
        defaults = get_default_params()
        result = analyze_video("dummy.mp4", defaults, metrics_override=_baseline_metrics())
        self.assertEqual(result.changes, [])
        self.assertEqual(result.warnings, [])
        self.assertFalse(result.has_changes_or_warnings())
        self.assertEqual(result.profile, "Clean Slide Deck")
        self.assertEqual(result.confidence, "High")

    def test_corner_pip_enables_mask_and_sets_corner(self):
        defaults = get_default_params()
        metrics = _baseline_metrics(
            detected_pip_box=[0.70, 0.60, 0.28, 0.36],
            detected_pip_mode=PresenterMaskMode.BOTTOM_RIGHT.value,
        )
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertTrue(result.recommended_params["mask_presenter"])
        self.assertEqual(result.recommended_params["presenter_mode"], PresenterMaskMode.BOTTOM_RIGHT)
        self.assertIn("Corner PiP", result.profile)
        changed_names = {c.name for c in result.changes}
        self.assertIn("mask_presenter", changed_names)
        self.assertIn("presenter_mode", changed_names)

    def test_full_frame_cutaways_raise_min_duration_and_keep_filter_on(self):
        defaults = get_default_params()
        defaults["filter_narrator_frames"] = False
        metrics = _baseline_metrics(narrator_rate=0.35, gallery_rate=0.15)
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertTrue(result.recommended_params["filter_narrator_frames"])
        self.assertGreaterEqual(result.recommended_params["min_slide_duration"], 3.0)
        self.assertIn("Webinar", result.profile)

    def test_dark_mode_adjusts_ssim_and_avoids_clipping_thin_borders(self):
        defaults = get_default_params()
        defaults["canvas_auto_crop"] = True
        metrics = _baseline_metrics(
            median_luminance=38.0,
            has_border_crop=True,
            border_removed_ratio=0.09,
        )
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertFalse(result.recommended_params["canvas_auto_crop"])
        self.assertLessEqual(result.recommended_params["similarity_threshold"], 0.90)
        self.assertIn("Dark Mode", result.profile)

    def test_pillarbox_4_3_enables_canvas_auto_crop(self):
        defaults = get_default_params()
        metrics = _baseline_metrics(
            has_border_crop=True,
            border_removed_ratio=0.25,
        )
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertTrue(result.recommended_params["canvas_auto_crop"])
        self.assertIn("Letterbox / 4:3", result.profile)

    def test_fast_cut_pace_tightens_interval_and_settle_time(self):
        defaults = get_default_params()
        metrics = _baseline_metrics(jump_pace_rate=0.85, static_plateau_rate=0.75)
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertEqual(result.recommended_params["sample_interval"], 0.5)
        self.assertLessEqual(result.recommended_params["debounce_settle_time"], 1.0)
        self.assertLessEqual(result.recommended_params["min_slide_duration"], 1.5)
        self.assertIn("Fast-Cut", result.profile)

    def test_progressive_builds_increase_debounce_and_keep_global_dedup(self):
        defaults = get_default_params()
        defaults["prune_global_duplicates"] = False
        metrics = _baseline_metrics(partial_frame_change_rate=0.45)
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertGreaterEqual(result.recommended_params["debounce_settle_time"], 3.5)
        self.assertTrue(result.recommended_params["prune_global_duplicates"])
        self.assertIn("Progressive Builds", result.profile)

    def test_low_res_noisy_footage_relaxes_similarity_threshold(self):
        defaults = get_default_params()
        metrics = _baseline_metrics(height=480, noise_estimate=18.5)
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertLessEqual(result.recommended_params["similarity_threshold"], 0.87)
        self.assertIn("Low-Res / Noisy", result.profile)

    def test_continuous_animation_warns_without_aggressive_changes(self):
        defaults = get_default_params()
        metrics = _baseline_metrics(
            static_plateau_rate=0.10,
            mean_burst_motion=14.0,
            detected_pip_box=[0.70, 0.60, 0.28, 0.36],
            detected_pip_mode=PresenterMaskMode.BOTTOM_RIGHT.value,
        )
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertTrue(result.warnings)
        self.assertTrue(any("continuous animation" in w.lower() for w in result.warnings))
        self.assertFalse(result.recommended_params["mask_presenter"])

    def test_hybrid_layout_emits_warning(self):
        defaults = get_default_params()
        metrics = _baseline_metrics(hybrid_layout_detected=True)
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertTrue(any("mixed layout" in w.lower() for w in result.warnings))

    def test_insufficient_samples_keeps_current_params_with_warning(self):
        defaults = get_default_params()
        defaults["similarity_threshold"] = 0.95
        metrics = _baseline_metrics(windows_sampled=1)
        result = analyze_video("dummy.mp4", defaults, metrics_override=metrics)
        self.assertEqual(result.recommended_params["similarity_threshold"], 0.95)
        self.assertEqual(result.changes, [])
        self.assertEqual(result.confidence, "Low")
        self.assertTrue(result.warnings)

    def test_bounds_clamping(self):
        for name, (lo, hi, _step) in PARAM_BOUNDS.items():
            self.assertEqual(clamp_param(name, lo - 100), lo)
            self.assertEqual(clamp_param(name, hi + 100), hi)

    def test_missing_file_falls_back_gracefully(self):
        defaults = get_default_params()
        result = analyze_video("definitely_does_not_exist_12345.mp4", defaults, use_cache=False)
        self.assertEqual(result.changes, [])
        self.assertTrue(result.warnings)
        self.assertEqual(result.confidence, "Low")


class TestPreTesterCacheAndBenchmark(unittest.TestCase):
    def test_cache_hit_and_version_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_video = os.path.join(tmp, "sample.mp4")
            with open(fake_video, "wb") as f:
                f.write(b"fake-video-bytes")
            cache_path = os.path.join(tmp, "cache.json")

            vid = compute_video_identity(fake_video)
            key = build_cache_key(vid, 120.0, PRETESTER_VERSION)
            saved = recommend_parameters(
                _baseline_metrics(has_border_crop=True, border_removed_ratio=0.25),
                get_default_params(),
            )
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({key: saved.to_dict()}, f)

            hit = analyze_video(
                fake_video,
                get_default_params(),
                use_cache=True,
                cache_path=cache_path,
                duration_sec_override=120.0,
            )
            self.assertTrue(hit.cache_hit)
            self.assertTrue(hit.recommended_params["canvas_auto_crop"])

            stale_key = build_cache_key(vid, 120.0, "0.0.1-stale")
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({stale_key: saved.to_dict()}, f)
            miss = analyze_video(
                fake_video,
                get_default_params(),
                use_cache=True,
                cache_path=cache_path,
                duration_sec_override=120.0,
            )
            self.assertFalse(miss.cache_hit)

    def test_benchmark_suite_and_report_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_vid = os.path.join(tmp, "talk.mp4")
            with open(fake_vid, "wb") as f:
                f.write(b"0")

            def fake_pretest(src, params):
                return recommend_parameters(
                    _baseline_metrics(has_border_crop=True, border_removed_ratio=0.25),
                    params,
                    elapsed_ms=250,
                )

            def fake_extract(src, params):
                return (18 if params.get("canvas_auto_crop") else 20), 1.5

            csv_path = os.path.join(tmp, "report.csv")
            md_path = os.path.join(tmp, "report.md")
            rows = run_benchmark_suite(
                [fake_vid],
                output_report_path=csv_path,
                pretest_fn=fake_pretest,
                extractor_fn=fake_extract,
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].default_slides, 20)
            self.assertEqual(rows[0].tuned_slides, 18)
            self.assertTrue(os.path.exists(csv_path))

            export_benchmark_report(rows, md_path)
            self.assertTrue(os.path.exists(md_path))
            md = format_benchmark_markdown(rows)
            self.assertIn("talk.mp4", md)
            self.assertIn("Letterbox / 4:3", md)


if __name__ == "__main__":
    unittest.main()
