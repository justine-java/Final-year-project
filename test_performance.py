"""
test_performance.py
====================
Measures REAL end-to-end recognition latency on your actual trained model
and pipeline (Haar cascade / MTCNN detection -> VGG-Face embedding ->
linear SVM classification), broken down stage by stage.

This produces genuine timing data for Section 5.4.3 Performance Testing —
no estimated or illustrative numbers, only measurements taken from your
own system running on your own machine.

HOW TO USE
----------
1. Create three folders of test images, one per lighting condition you
   want to report on:

       test_images/good_lighting/        (10-20 frontal face photos)
       test_images/moderate_lighting/    (10-20 photos, partial occlusion ok)
       test_images/low_lighting/         (10-20 photos taken in dim light)

   These can be photos of any enrolled person, or even unknown faces —
   timing does not depend on whether the prediction is correct, only on
   how long each pipeline stage takes.

2. Make sure face_recognition_model.pkl and label_encoder.pkl already
   exist in this folder (i.e. you have already trained your model).

3. Run:
       python test_performance.py

4. Two outputs are produced:
   - A results table printed to the terminal (paste directly into your
     report Table 5.3)
   - performance_results.csv with every individual trial's raw timings,
     which you should attach as an appendix to support your report figures

WHY THIS MATTERS FOR YOUR REPORT
---------------------------------
Examiners can ask "how were these numbers measured?" This script logs the
exact methodology: number of trials, hardware info, and per-stage timing
using Python's time.perf_counter() (a high-resolution monotonic clock,
more accurate than time.time() for measuring short durations).
"""

import cv2
import os
import sys
import time
import platform
import statistics
import pickle
import csv
import numpy as np
from deepface import DeepFace

# ── Configuration — match these to your actual main.py settings ──────────
MODEL_SAVE_PATH         = "face_recognition_model.pkl"
LABEL_ENCODER_SAVE_PATH = "label_encoder.pkl"
EMBEDDING_MODEL         = "VGG-Face"
DETECTOR_BACKEND        = "mtcnn"
CONFIDENCE_THRESHOLD    = 0.65

TEST_IMAGE_ROOT = "test_images"
CONDITIONS = [
    ("good_lighting",     "Good Lighting, Frontal"),
    ("moderate_lighting", "Moderate Lighting, Partial Occlusion"),
    ("low_lighting",      "Low Lighting"),
]

OUTPUT_CSV = "performance_results.csv"


def load_model():
    """Loads the trained SVM and label encoder. Exits with a clear message
    if they are not found, since timing without a real model would not
    reflect actual system performance."""
    if not (os.path.exists(MODEL_SAVE_PATH) and os.path.exists(LABEL_ENCODER_SAVE_PATH)):
        print("ERROR: Trained model files not found.")
        print(f"  Expected: {MODEL_SAVE_PATH} and {LABEL_ENCODER_SAVE_PATH}")
        print("  Train your model first by running main.py and capturing a dataset.")
        sys.exit(1)

    with open(MODEL_SAVE_PATH, "rb") as f:
        model = pickle.load(f)
    with open(LABEL_ENCODER_SAVE_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    return model, label_encoder


def warm_up_model(model, label_encoder):
    """
    Runs one throwaway inference BEFORE timing begins, to force DeepFace
    to load the VGG-Face weights (~580MB) and MTCNN detector into memory.

    Without this, the very first timed image in the entire run absorbs
    several extra seconds of one-time model loading cost, which is NOT
    representative of real operational latency — in the actual deployed
    app, this loading happens once at startup via load_models_on_startup(),
    not on every frame. Excluding it here makes the timing results reflect
    genuine steady-state recognition performance.
    """
    print("\nWarming up model (loading VGG-Face + MTCNN weights into memory)...")
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)

    t0 = time.perf_counter()
    try:
        _ = DeepFace.represent(
            dummy,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
    except Exception:
        pass   # dummy black image may not contain a face — that's fine,
               # the goal is purely to trigger model loading
    t1 = time.perf_counter()

    warm_up_ms = (t1 - t0) * 1000
    print(f"Warm-up complete in {warm_up_ms:.0f} ms "
          f"(one-time cost, excluded from Table 5.3 averages).")
    return warm_up_ms


def time_single_image(img_path, model, label_encoder):
    """
    Runs one image through the full recognition pipeline and returns a
    dict of timings for each stage in milliseconds, matching the real
    stages in _realtime_recognition_thread() / upload_image_for_recognition()
    inside main.py:
        1. Frame read from disk (stand-in for camera read)
        2. Face detection + embedding extraction (DeepFace.represent)
        3. SVM classification (predict_proba)
        4. Total end-to-end time

    Returns None if no face was detected in the image (excluded from
    averages, consistent with how main.py would also produce no result).
    """
    timings = {}

    # Stage 1 — frame acquisition
    t0 = time.perf_counter()
    frame = cv2.imread(img_path)
    t1 = time.perf_counter()
    if frame is None:
        return None
    timings["read_ms"] = (t1 - t0) * 1000

    # Stage 2 — detection + embedding extraction
    # This is the most expensive stage — MTCNN detection, face alignment,
    # and the VGG-Face forward pass through all 16 layers all happen here.
    t2 = time.perf_counter()
    try:
        embedding_objs = DeepFace.represent(
            frame,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
    except Exception as e:
        print(f"  Skipped {os.path.basename(img_path)}: {e}")
        return None
    t3 = time.perf_counter()

    if not embedding_objs:
        return None   # no face detected — excluded from latency averages

    timings["detect_embed_ms"] = (t3 - t2) * 1000

    # Stage 3 — SVM classification
    t4 = time.perf_counter()
    embedding = np.array(embedding_objs[0]["embedding"]).reshape(1, -1)
    probabilities = model.predict_proba(embedding)[0]
    predicted_idx = np.argmax(probabilities)
    confidence = probabilities[predicted_idx]
    t5 = time.perf_counter()
    timings["classify_ms"] = (t5 - t4) * 1000

    predicted_name = (
        label_encoder.inverse_transform([predicted_idx])[0]
        if confidence >= CONFIDENCE_THRESHOLD else "Unknown"
    )
    timings["predicted_name"] = predicted_name
    timings["confidence"] = float(confidence)

    # Total end-to-end latency — this is the figure that goes in Table 5.3
    timings["total_ms"] = timings["read_ms"] + timings["detect_embed_ms"] + timings["classify_ms"]

    return timings


def run_condition(folder_path, condition_label, model, label_encoder, csv_writer):
    """
    Processes every image in one condition folder, prints per-image
    progress, and returns the list of total_ms values for averaging.
    """
    if not os.path.isdir(folder_path):
        print(f"  Folder not found: {folder_path} — skipping this condition.")
        return []

    image_files = [
        f for f in sorted(os.listdir(folder_path))
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not image_files:
        print(f"  No images found in {folder_path} — skipping.")
        return []

    print(f"\n  Testing condition: {condition_label}  ({len(image_files)} images)")

    all_totals = []
    for img_name in image_files:
        img_path = os.path.join(folder_path, img_name)
        result = time_single_image(img_path, model, label_encoder)

        if result is None:
            print(f"    {img_name:30s}  NO FACE DETECTED — excluded")
            continue

        all_totals.append(result["total_ms"])
        print(f"    {img_name:30s}  total={result['total_ms']:7.1f} ms  "
              f"(detect+embed={result['detect_embed_ms']:7.1f} ms, "
              f"classify={result['classify_ms']:5.1f} ms)  "
              f"-> {result['predicted_name']} ({result['confidence']:.2f})")

        csv_writer.writerow([
            condition_label, img_name,
            f"{result['read_ms']:.2f}",
            f"{result['detect_embed_ms']:.2f}",
            f"{result['classify_ms']:.2f}",
            f"{result['total_ms']:.2f}",
            result["predicted_name"],
            f"{result['confidence']:.4f}"
        ])

    return all_totals


def main():
    print("=" * 70)
    print("BLACK_AT_FACE_SYSTEMS — PERFORMANCE TESTING")
    print("=" * 70)
    print(f"Platform     : {platform.system()} {platform.release()}")
    print(f"Processor    : {platform.processor() or 'unknown'}")
    print(f"Python       : {platform.python_version()}")
    print(f"Embedding    : {EMBEDDING_MODEL}")
    print(f"Detector     : {DETECTOR_BACKEND}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print("=" * 70)

    model, label_encoder = load_model()
    print(f"Model loaded. Enrolled persons: {list(label_encoder.classes_)}")

    warm_up_ms = warm_up_model(model, label_encoder)

    results_summary = []

    with open(OUTPUT_CSV, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "condition", "image", "read_ms", "detect_embed_ms",
            "classify_ms", "total_ms", "predicted_name", "confidence"
        ])

        for folder_name, label in CONDITIONS:
            folder_path = os.path.join(TEST_IMAGE_ROOT, folder_name)
            totals = run_condition(folder_path, label, model, label_encoder, writer)

            if totals:
                avg_latency_ms = statistics.mean(totals)
                stdev_ms       = statistics.stdev(totals) if len(totals) > 1 else 0.0
                min_ms         = min(totals)
                max_ms         = max(totals)
                throughput_fps = 1000.0 / avg_latency_ms
                results_summary.append({
                    "condition":  label,
                    "n":          len(totals),
                    "avg_ms":     avg_latency_ms,
                    "stdev_ms":   stdev_ms,
                    "min_ms":     min_ms,
                    "max_ms":     max_ms,
                    "fps":        throughput_fps,
                })
            else:
                results_summary.append({
                    "condition": label, "n": 0, "avg_ms": None,
                    "stdev_ms": None, "min_ms": None, "max_ms": None, "fps": None
                })

    # ── Final report-ready table ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("TABLE 5.3 — PERFORMANCE TESTING RESULTS ")
    print("=" * 70)
    print(f"(Model warm-up cost of {warm_up_ms:.0f} ms was measured separately "
          f"and excluded from the averages below, as it reflects a one-time "
          f"model-loading cost that occurs once at application startup, not "
          f"per recognition event.)\n")
    print(f"{'Condition':<40s} {'Trials':>7s} {'Avg (ms)':>10s} {'Min-Max (ms)':>16s} {'Throughput (fps)':>18s}")
    print("-" * 95)
    for r in results_summary:
        if r["avg_ms"] is None:
            print(f"{r['condition']:<40s} {'--':>7s} {'NO DATA':>10s} {'--':>16s} {'NO DATA':>18s}")
        else:
            range_str = f"{r['min_ms']:.0f}-{r['max_ms']:.0f}"
            print(f"{r['condition']:<40s} {r['n']:>7d} "
                  f"{r['avg_ms']:>8.1f} {range_str:>16s} {r['fps']:>15.1f} fps")
    print("-" * 95)

    threshold_ms = 3000
    print(f"\nReal-time threshold from NFR: {threshold_ms} ms")
    for r in results_summary:
        if r["avg_ms"] is not None:
            status = "PASS" if r["avg_ms"] < threshold_ms else "FAIL"
            print(f"  {r['condition']:<40s} -> {status}")

    print(f"\nRaw per-trial data saved to: {OUTPUT_CSV}")
    print("Attach this CSV as an appendix to support reported averages.")
    print("=" * 70)


if __name__ == "__main__":
    main()
