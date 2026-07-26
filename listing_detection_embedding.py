"""
Listing 6.2: MTCNN Detection and VGG-Face Embedding Extraction
==============================================================
Black_At_Face_Systems — Real-Time Face Recognition System
Onyango Justine & Acola Brenda Hope, Lira University, 2026

Extracted from: main.py
  - Detection stage  : _realtime_recognition_thread() (lines ~1003–1025)
  - Embedding stage  : _realtime_recognition_thread() (lines ~1021–1031)
  - CLAHE pre-processing : apply_clahe()             (lines ~126–143)

This listing covers the two-stage face processing pipeline used at
inference time in the real-time recognition thread:

  STAGE 1 — CLAHE Pre-processing (lighting normalisation)
            Applies Contrast Limited Adaptive Histogram Equalisation
            in LAB colour space before detection to improve performance
            under poor or uneven lighting conditions.

  STAGE 2 — Haar Cascade + MTCNN Detection
            Haar Cascade rapidly identifies candidate face regions.
            Those crops are passed to MTCNN (via DeepFace) which
            refines alignment using five facial landmarks before
            handing the crop to the embedding model.

  STAGE 3 — VGG-Face Embedding Extraction
            DeepFace.represent() with model_name="VGG-Face" and
            detector_backend="mtcnn" converts each aligned face crop
            into a 4096-dimensional embedding vector, which is then
            reshaped to (1, 4096) for the SVM classifier.
"""

import cv2
import numpy as np
from deepface import DeepFace

# ── Constants (defined at module level in main.py) ────────────────────────
EMBEDDING_MODEL  = "VGG-Face"  # deep CNN producing a 4096-D embedding
DETECTOR_BACKEND = "mtcnn"     # Multi-Task Cascaded CNN for face alignment


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 1 — CLAHE PRE-PROCESSING   (apply_clahe)
# ═════════════════════════════════════════════════════════════════════════════

def apply_clahe(frame):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalisation) in
    LAB colour space to normalise lighting across video frames.

    Enhances only the L (Lightness) channel, preserving colour information.
    clipLimit=2.0     — prevents noise amplification in flat/uniform regions.
    tileGridSize=(8,8) — applies local contrast enhancement across 8×8 tiles.

    Called before both Haar Cascade detection and VGG-Face embedding
    extraction, ensuring that both models receive a consistently lit input.
    Directly addresses the low-light performance limitation identified
    during system testing (6.9 fps / reduced accuracy under poor lighting).
    """
    # Convert BGR → LAB colour space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    # Separate into L (lightness), A and B (colour opponent channels)
    l, a, b = cv2.split(lab)

    # Create CLAHE object and apply only to the L channel
    clahe      = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)

    # Merge the enhanced L channel back with the unchanged A and B channels
    lab_merged = cv2.merge((l_enhanced, a, b))

    # Convert LAB → BGR for downstream OpenCV and DeepFace processing
    return cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 2 — HAAR CASCADE DETECTION
# ═════════════════════════════════════════════════════════════════════════════

def detect_faces_haar(frame):
    """
    Stage 1 of the two-stage detection pipeline.

    Uses OpenCV's Haar Cascade frontal face classifier for rapid detection
    of face regions within the current video frame.

    Parameters
    ----------
    frame : numpy.ndarray — CLAHE-enhanced BGR video frame

    Returns
    -------
    faces     : list of (x, y, w, h) bounding boxes
    gray      : greyscale version of the enhanced frame (for visualisation)

    Why Haar Cascade first?
    -----------------------
    Haar Cascade is extremely fast and runs comfortably within the real-time
    constraint. It narrows the search space to candidate regions before
    the heavier MTCNN alignment (invoked inside DeepFace.represent()) is
    applied only to those crops, saving significant computation.
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    # Convert the CLAHE-enhanced frame to greyscale for Haar detection
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces:
    #   scaleFactor=1.3  — image is scaled down by 30% at each pyramid level
    #   minNeighbors=5   — minimum rectangles needed to retain a detection
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    return faces, gray


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 3 — MTCNN ALIGNMENT + VGG-FACE EMBEDDING EXTRACTION
# ═════════════════════════════════════════════════════════════════════════════

def extract_embedding(face_img_bgr):
    """
    Stage 2 of the detection pipeline + full embedding extraction.

    Passes the Haar Cascade face crop to DeepFace.represent(), which
    internally applies MTCNN for precise landmark-based alignment before
    feeding the aligned crop to VGG-Face to produce the embedding vector.

    Parameters
    ----------
    face_img_bgr : numpy.ndarray — BGR face crop from Haar Cascade detection

    Returns
    -------
    embedding : numpy.ndarray of shape (1, 4096), or None if extraction fails

    MTCNN inside DeepFace
    ---------------------
    Setting detector_backend="mtcnn" causes DeepFace to run MTCNN's
    three-stage cascaded network (P-Net, R-Net, O-Net) on the crop.
    O-Net returns five facial landmarks (two eyes, nose, two mouth
    corners) used to geometrically align the face to a canonical
    orientation before VGG-Face processes it.

    This two-step approach — Haar Cascade for speed, MTCNN for precise
    alignment — ensures the embedding model receives a well-normalised
    input regardless of slight head pose or camera angle variation.

    VGG-Face output
    ---------------
    The VGG-Face model produces a 4096-dimensional embedding vector.
    Each dimension encodes a learned facial feature. Embeddings for the
    same person cluster together in this space, while embeddings for
    different persons are separated — a property exploited by the
    linear SVM classifier (see Listing 6.1).
    """
    try:
        # DeepFace.represent():
        #   model_name="VGG-Face"  → use VGG-Face CNN for feature extraction
        #   detector_backend="mtcnn" → MTCNN for internal alignment
        #   enforce_detection=False → return [] instead of raising ValueError
        #                             when no face is found (prevents crashes)
        embedding_objs = DeepFace.represent(
            face_img_bgr,
            model_name=EMBEDDING_MODEL,        # "VGG-Face"
            detector_backend=DETECTOR_BACKEND, # "mtcnn"
            enforce_detection=False
        )

        if not embedding_objs:
            # No face detected by MTCNN inside the crop — skip this region
            return None

        # embedding_objs[0]["embedding"] is a Python list of 4096 floats
        # Reshape to (1, 4096) — the shape expected by SVC.predict_proba()
        embedding = np.array(embedding_objs[0]["embedding"]).reshape(1, -1)

        return embedding  # shape: (1, 4096)

    except Exception as e:
        print(f"Embedding extraction error: {e}")
        return None


# ═════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE — as used in _realtime_recognition_thread()
# ═════════════════════════════════════════════════════════════════════════════

def process_frame(frame):
    """
    Runs the complete detection and embedding pipeline on a single frame.
    This mirrors the exact sequence in _realtime_recognition_thread():

        frame  = apply_clahe(frame)                  # CLAHE lighting fix
        gray   = cv2.cvtColor(frame, BGR2GRAY)        # Haar preprocessing
        faces  = face_cascade.detectMultiScale(...)   # Haar detection
        for (x, y, w, h) in faces:
            face_img_bgr = frame[y:y+h, x:x+w]       # Crop face region
            embedding_objs = DeepFace.represent(...)  # MTCNN + VGG-Face
            embedding = np.array(...).reshape(1, -1)  # Shape for SVM

    Returns a list of embedding arrays — one per detected face in the frame.
    """
    results = []

    # ── Stage 1: CLAHE pre-processing ─────────────────────────────────────
    frame = apply_clahe(frame)

    # ── Stage 2: Haar Cascade face detection ──────────────────────────────
    faces, gray = detect_faces_haar(frame)

    for (x, y, w, h) in faces:
        # Crop the detected face region from the CLAHE-enhanced frame
        face_img_bgr = frame[y:y + h, x:x + w]

        # Guard against empty crops (can occur at frame edges)
        if face_img_bgr.size == 0:
            continue

        # ── Stage 3: MTCNN alignment + VGG-Face embedding ─────────────────
        embedding = extract_embedding(face_img_bgr)

        if embedding is not None:
            results.append({
                "bbox":      (x, y, w, h),
                "embedding": embedding        # shape (1, 4096) — ready for SVM
            })

        # Visualise detection box on the original frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return results, frame


# ── Example usage ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Open webcam or replace 0 with an RTSP URL for IP camera
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("No camera found.")
    else:
        ret, frame = cap.read()
        if ret:
            detections, annotated = process_frame(frame)
            print(f"Detected {len(detections)} face(s) in frame.")
            for i, det in enumerate(detections):
                bbox = det["bbox"]
                emb  = det["embedding"]
                print(f"  Face {i+1}: bbox={bbox}, embedding shape={emb.shape}")
        cap.release()
