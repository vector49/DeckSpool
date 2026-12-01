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

"""Lossless PDF assembly and Canvas Auto-Cropping using img2pdf."""

import os
import tempfile
import logging
from typing import List, Optional, Callable
import numpy as np
import cv2
import img2pdf

from deckspool.config import TimestampPosition
from deckspool.detector import Slide
from deckspool.roi import detect_canvas_crop_box

logger = logging.getLogger(__name__)


class PDFBuilderError(Exception):
    """Raised when PDF compilation fails."""
    pass


def format_slide_timestamp(seconds: float, include_hours: bool = False) -> str:
    """Formats slide capture time as HH:MM:SS (>= 1h videos) or MM:SS (< 1h videos)."""
    total_sec = max(0, int(seconds))
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if include_hours or hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def draw_timestamp_overlay(
    frame_bgr: np.ndarray,
    timestamp_text: str,
    position: TimestampPosition = TimestampPosition.BOTTOM_RIGHT,
) -> np.ndarray:
    """Draws a small solid black rectangle with white timestamp text in the selected corner."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, (h / 1080.0) * 0.75)
    thickness = max(1, int(round(font_scale * 2)))

    (text_w, text_h), _ = cv2.getTextSize(timestamp_text, font, font_scale, thickness)
    pad_x = max(6, int(round(font_scale * 12)))
    pad_y = max(4, int(round(font_scale * 10)))
    box_w = text_w + 2 * pad_x
    box_h = text_h + 2 * pad_y
    margin = max(8, int(round(h * 0.015)))

    if position == TimestampPosition.TOP_LEFT:
        x1, y1 = margin, margin
    elif position == TimestampPosition.TOP_RIGHT:
        x1, y1 = w - margin - box_w, margin
    elif position == TimestampPosition.BOTTOM_LEFT:
        x1, y1 = margin, h - margin - box_h
    else:  # TimestampPosition.BOTTOM_RIGHT
        x1, y1 = w - margin - box_w, h - margin - box_h

    x1 = max(0, min(max(0, w - box_w), x1))
    y1 = max(0, min(max(0, h - box_h), y1))
    x2 = min(w, x1 + box_w)
    y2 = min(h, y1 + box_h)

    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), -1)
    text_x = x1 + pad_x
    text_y = y1 + pad_y + text_h
    cv2.putText(out, timestamp_text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def compile_slides_to_pdf(
    slides: List[Slide],
    output_path: str,
    canvas_auto_crop: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
    add_timestamp: bool = False,
    timestamp_position: TimestampPosition = TimestampPosition.BOTTOM_RIGHT,
    video_duration_sec: Optional[float] = None,
) -> str:
    """Compiles unique high-resolution slides into a clean, lossless PDF.
    
    Args:
        slides: List of Slide objects with high-res BGR frames.
        output_path: Path to write the output PDF.
        canvas_auto_crop: Whether to automatically detect and crop black borders.
        progress_callback: Callback for status updates.
        
    Returns:
        Absolute path to the compiled PDF file.
    """
    if not slides:
        raise PDFBuilderError("No slides were extracted to compile into a PDF.")

    temp_image_paths: List[str] = []
    temp_dir = tempfile.mkdtemp(prefix="deckspool_slides_")

    try:
        # Detect global canvas crop box across all slides if enabled
        crop_box = None
        if canvas_auto_crop:
            if progress_callback:
                progress_callback("Detecting canvas dimensions & cropping borders...")
            raw_frames = [s.frame_high_res for s in slides]
            crop_box = detect_canvas_crop_box(raw_frames)
            if crop_box:
                logger.info(f"Auto-crop box detected: {crop_box}")

        use_hours = (
            video_duration_sec >= 3600.0
            if video_duration_sec is not None
            else any(s.timestamp >= 3600.0 for s in slides)
        )

        total_slides = len(slides)
        for i, slide in enumerate(slides):
            if progress_callback and (i % max(1, total_slides // 5) == 0 or i == total_slides - 1):
                progress_callback(f"Preparing slide {i + 1} of {total_slides}...")

            frame = slide.frame_high_res

            # Apply auto-crop if detected
            if crop_box:
                x1, y1, x2, y2 = crop_box
                frame = frame[y1:y2, x1:x2]

            if add_timestamp:
                ts_text = format_slide_timestamp(slide.timestamp, include_hours=use_hours)
                frame = draw_timestamp_overlay(frame, ts_text, timestamp_position)

            temp_img_path = os.path.join(temp_dir, f"slide_{i:04d}.png")
            # Write lossless PNG
            success = cv2.imwrite(temp_img_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 4])
            if not success or not os.path.exists(temp_img_path):
                raise PDFBuilderError(f"Failed to encode temporary slide frame #{i + 1}")
            temp_image_paths.append(temp_img_path)

        if progress_callback:
            progress_callback("Assembling PDF document with img2pdf...")

        # Ensure parent output directory exists
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        # Lossless compilation using img2pdf
        with open(output_path, "wb") as f:
            f.write(img2pdf.convert(temp_image_paths))

        logger.info(f"Successfully generated PDF with {total_slides} slides: {output_path}")
        return os.path.abspath(output_path)

    except Exception as e:
        logger.error(f"PDF compilation error: {e}", exc_info=True)
        if isinstance(e, PDFBuilderError):
            raise
        raise PDFBuilderError(f"Failed to compile PDF: {str(e)}")

    finally:
        # Clean up temporary frame images and directory
        for p in temp_image_paths:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        try:
            if os.path.exists(temp_dir):
                os.rmdir(temp_dir)
        except Exception:
            pass
