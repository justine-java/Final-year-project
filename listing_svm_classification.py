"""
Listing 6.1: Linear SVM Classification with Confidence Thresholding
=====================================================================
Black_At_Face_Systems — Real-Time Face Recognition System
Onyango Justine & Acola Brenda Hope, Lira University, 2026

Extracted from: main.py
  - Training logic  : train_model()           (lines ~882–960)
  - Inference logic : _realtime_recognition_thread() (lines ~1003–1113)

This listing covers two stages:
  PART A — Model Training
            Collects VGG-Face embeddings for all enrolled persons,
            encodes labels, trains a linear kernel SVM with an 80/20
            train/test split, evaluates accuracy, then refits on all
            data and serialises the model to disk.

  PART B — Real-Time Classification with Confidence Thresholding
            At runtime, the trained SVM receives an embedding vector
            from a detected face, returns per-class probabilities, and
            applies a 0.65 confidence threshold to decide whether the
            prediction is accepted or labelled "Unknown".
"""

import os
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from deepface import DeepFace

# ── Constants (defined once at module level in main.py) ───────────────────
DATA_DIR               = "data"
MODEL_SAVE_PATH        = "face_recognition_model.pkl"
LABEL_ENCODER_SAVE_PATH = "label_encoder.pkl"
EMBEDDING_MODEL        = "VGG-Face"   # produces a 4096-D embedding vector
DETECTOR_BACKEND       = "mtcnn"      # MTCNN used for face alignment
CONFIDENCE_THRESHOLD   = 0.65         # predictions below this → "Unknown"


# ═════════════════════════════════════════════════════════════════════════════
# PART A — MODEL TRAINING   (train_model)
# ═════════════════════════════════════════════════════════════════════════════

def train_model():
    """
    Trains the Linear SVM classifier on VGG-Face embeddings.

    Workflow
    --------
    1. Iterate over every enrolled person's image directory.
    2. Extract a 4096-D VGG-Face embedding from each image using DeepFace.
    3. Encode string person-names to integers with LabelEncoder.
    4. Split 80% / 20% for training and held-out evaluation.
    5. Fit SVC(kernel='linear', probability=True) on the training split.
    6. Evaluate test-set accuracy and print the result.
    7. Refit on ALL data so the final model uses every available sample.
    8. Serialise the model and label encoder to disk with pickle.

    Why linear kernel?
    ------------------
    VGG-Face embeddings are 4096-dimensional. In high-dimensional spaces
    the classes tend to be linearly separable, making a linear kernel both
    accurate and computationally faster than RBF at inference time.

    Why probability=True?
    ---------------------
    Enables predict_proba() at inference time so a confidence score can be
    computed and compared against CONFIDENCE_THRESHOLD (see Part B).
    """

    representations, labels = [], []

    # ── Step 1: Collect VGG-Face embeddings for every enrolled person ──────
    person_names = [
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    ]

    for person_name in person_names:
        person_dir = os.path.join(DATA_DIR, person_name)

        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            img_path = os.path.join(person_dir, img_name)

            try:
                # MTCNN detects and aligns the face; VGG-Face produces the embedding
                embedding_objs = DeepFace.represent(
                    img_path,
                    model_name=EMBEDDING_MODEL,       # "VGG-Face"
                    detector_backend=DETECTOR_BACKEND, # "mtcnn"
                    enforce_detection=False            # returns [] rather than raising
                )

                if embedding_objs:
                    # embedding_objs[0]["embedding"] is a list of 4096 floats
                    representations.append(embedding_objs[0]["embedding"])
                    labels.append(person_name)

            except Exception as e:
                print(f"Could not get embedding for {img_path}: {e}")

    # ── Step 2: Encode string labels → integers ────────────────────────────
    label_encoder  = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    #   e.g. ["onyango", "Acola", "onyango"] → [1, 0, 1]

    # ── Step 3: 80/20 train/test split (stratified to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        representations,
        labels_encoded,
        test_size=0.20,
        random_state=42,
        stratify=labels_encoded   # ensures each split has the same class ratio
    )

    # ── Step 4: Train the linear SVM on the training split ─────────────────
    model = SVC(kernel='linear', probability=True)
    #            ^─── linear kernel: optimal for high-dimensional embeddings
    #                               probability=True: enables predict_proba()
    model.fit(X_train, y_train)

    # ── Step 5: Evaluate accuracy on the held-out test split ───────────────
    accuracy = model.score(X_test, y_test)
    print(f"[Training] Test accuracy: {accuracy:.2%}")

    # ── Step 6: Refit on ALL data before saving ─────────────────────────────
    # Using the full dataset gives the deployed model the most information.
    model.fit(representations, labels_encoded)

    # ── Step 7: Serialise model and label encoder to disk ──────────────────
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(model, f)           # saves the trained SVC object

    with open(LABEL_ENCODER_SAVE_PATH, 'wb') as f:
        pickle.dump(label_encoder, f)   # saves the LabelEncoder for decode

    print("[Training] Model and label encoder saved successfully.")
    return model, label_encoder


# ═════════════════════════════════════════════════════════════════════════════
# PART B — REAL-TIME CLASSIFICATION WITH CONFIDENCE THRESHOLDING
#           (_realtime_recognition_thread — inference section)
# ═════════════════════════════════════════════════════════════════════════════

def classify_face(face_img_bgr, model, label_encoder):
    """
    Classifies a single face crop using the trained linear SVM.

    Parameters
    ----------
    face_img_bgr  : numpy.ndarray  — BGR face crop from the video frame
    model         : sklearn SVC    — the trained linear kernel SVM
    label_encoder : LabelEncoder   — maps integer class indices → person names

    Returns
    -------
    predicted_name : str   — person name, or "Unknown" if below threshold
    confidence     : float — SVM probability score for the predicted class

    Threshold logic
    ---------------
    predict_proba() returns a probability for every enrolled class.
    np.argmax() selects the class with the highest probability.
    If that probability >= CONFIDENCE_THRESHOLD (0.65), the prediction
    is accepted. Otherwise the face is labelled "Unknown" to avoid
    false identifications — critical in a law-enforcement context.

    This mirrors the exact logic in _realtime_recognition_thread():
        probabilities = self.model.predict_proba(embedding)[0]
        predicted_idx = np.argmax(probabilities)
        confidence    = probabilities[predicted_idx]
        if confidence >= CONFIDENCE_THRESHOLD:
            predicted_name = self.label_encoder.inverse_transform(
                                 [predicted_idx])[0]
        else:
            predicted_name = "Unknown"
    """

    # ── Step 1: Generate VGG-Face embedding from the face crop ─────────────
    embedding_objs = DeepFace.represent(
        face_img_bgr,
        model_name=EMBEDDING_MODEL,        # "VGG-Face"
        detector_backend=DETECTOR_BACKEND,  # "mtcnn"
        enforce_detection=False
    )

    if not embedding_objs:
        return "Unknown", 0.0

    # Reshape to (1, 4096) — the shape expected by predict_proba()
    embedding = np.array(embedding_objs[0]["embedding"]).reshape(1, -1)

    # ── Step 2: SVM predicts per-class probabilities ────────────────────────
    probabilities = model.predict_proba(embedding)[0]
    # e.g. [0.02, 0.95, 0.03] for 3 enrolled persons

    # ── Step 3: Select the class with the highest probability ───────────────
    predicted_idx = np.argmax(probabilities)           # → index of best class
    confidence    = float(probabilities[predicted_idx]) # → probability score

    # ── Step 4: Apply confidence threshold ──────────────────────────────────
    if confidence >= CONFIDENCE_THRESHOLD:             # 0.65
        # Decode integer index back to person name string
        predicted_name = label_encoder.inverse_transform([predicted_idx])[0]
        # e.g. 1 → "onyango"
    else:
        # Below threshold — not confident enough to make an identification
        predicted_name = "Unknown"

    return predicted_name, confidence


# ── Example usage ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import cv2

    # Load pre-trained model and encoder from disk
    with open(MODEL_SAVE_PATH, "rb") as f:
        model = pickle.load(f)
    with open(LABEL_ENCODER_SAVE_PATH, "rb") as f:
        label_encoder = pickle.load(f)

    # Simulate classifying a test face image
    test_img = cv2.imread(os.path.join("data", "onyango", "onyango_001.jpg"))
    if test_img is not None:
        name, conf = classify_face(test_img, model, label_encoder)
        print(f"Predicted: {name}  |  Confidence: {conf:.2f}")
        if name == "Unknown":
            print("Below confidence threshold — no identification made.")
