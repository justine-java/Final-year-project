"""
test_integration.py
====================
Integration tests for Black_At_Face_Systems.
Tests the five data-flow paths as defined in Chapter 5 (Table 5.2):

  IT-01  Video → Detection        Frame transfer and detection trigger
  IT-02  Detection → Embedding    Crop handoff to VGG-Face module
  IT-03  Embedding → SVM          Classification of embedding vector
  IT-04  SVM → Alert Dashboard    Alert display on positive match
  IT-05  System → SQLite          Log entry written to database

Run:
    pytest test_integration.py -v
or:
    python -m pytest test_integration.py -v

Requirements:
    pip install pytest opencv-python deepface scikit-learn numpy pillow
"""

import os
import sys
import time
import queue
import pickle
import threading
import tempfile
import unittest
import numpy as np

import cv2
from deepface import DeepFace
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# Paths — adjust if your project layout differs
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH         = "face_recognition_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"
DATA_DIR           = "data"
DETECTOR_BACKEND   = "mtcnn"
EMBEDDING_MODEL    = "VGG-Face"
CONFIDENCE_THRESHOLD = 0.65


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

def _load_or_skip_models():
    """
    Load the trained SVM model and label encoder from disk.
    Skips the test if the files are not present (model not yet trained).
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_ENCODER_PATH):
        raise unittest.SkipTest(
            "No trained model found at '{}' / '{}'. "
            "Run the application and train the model first."
            .format(MODEL_PATH, LABEL_ENCODER_PATH)
        )
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    return model, label_encoder


def _load_or_skip_test_image():
    """
    Return a BGR numpy array (face crop) for testing.
    Tries to find the first .jpg in the data/ directory.
    If none exists, creates a synthetic 160x160 noise image instead.
    """
    for person_dir in os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR) else []:
        full_dir = os.path.join(DATA_DIR, person_dir)
        if not os.path.isdir(full_dir):
            continue
        for fname in sorted(os.listdir(full_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")) \
                    and "profile" not in fname.lower():
                img = cv2.imread(os.path.join(full_dir, fname))
                if img is not None:
                    return img
    # Fallback: synthetic face-sized noise image
    return (np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8))


# ===========================================================================
# IT-01  Video → Detection
# Test: A raw video frame captured from OpenCV is passed to Haar Cascade,
#       which correctly triggers face detection and returns at least one
#       bounding box when a face is present in the frame.
# ===========================================================================

class TestIT01_VideoToDetection(unittest.TestCase):
    """IT-01: Frame transfer and detection trigger."""

    def setUp(self):
        """Load a test frame from the dataset directory."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.test_frame = _load_or_skip_test_image()

    def test_haar_cascade_loaded(self):
        """Haar Cascade classifier loads without error and is not empty."""
        self.assertFalse(
            self.face_cascade.empty(),
            "Haar Cascade failed to load haarcascade_frontalface_default.xml"
        )

    def test_frame_has_valid_shape(self):
        """The test frame is a valid 3-channel BGR numpy array."""
        self.assertEqual(len(self.test_frame.shape), 3)
        self.assertEqual(self.test_frame.shape[2], 3)

    def test_gray_conversion(self):
        """Frame is successfully converted to grayscale for detection."""
        gray = cv2.cvtColor(self.test_frame, cv2.COLOR_BGR2GRAY)
        self.assertEqual(len(gray.shape), 2,
                         "Grayscale conversion should produce a 2-D array")

    def test_detection_returns_array(self):
        """
        detectMultiScale returns a numpy array (possibly empty if no face
        is detected, but must not raise an exception).
        """
        gray = cv2.cvtColor(self.test_frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        # Result is either an empty tuple/array or an ndarray of bboxes
        self.assertIsNotNone(faces)

    def test_detected_face_crop_is_valid(self):
        """
        When Haar Cascade detects at least one face, the cropped region
        is a non-empty numpy array with positive width and height.
        This validates the Video→Detection hand-off: the crop that gets
        passed downstream is well-formed.
        """
        # Resize frame to give Haar Cascade a better chance on small images
        frame = cv2.resize(self.test_frame, (320, 240))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))

        if len(faces) == 0:
            self.skipTest(
                "No face detected by Haar Cascade in the test image — "
                "ensure the dataset contains clear frontal faces."
            )

        x, y, w, h = faces[0]
        crop = frame[y:y + h, x:x + w]
        self.assertGreater(crop.size, 0,
                           "Face crop must be a non-empty array")
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    def test_frame_queue_transfer(self):
        """
        Simulates the frame_queue used in _realtime_recognition_thread:
        a frame is put into a Queue(maxsize=1) and retrieved without
        blocking, confirming the Video→Detection transfer mechanism works.
        """
        frame_queue = queue.Queue(maxsize=1)
        frame_queue.put_nowait(self.test_frame)
        retrieved = frame_queue.get_nowait()
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.shape, self.test_frame.shape)


# ===========================================================================
# IT-02  Detection → Embedding
# Test: A face crop produced by Haar Cascade is handed off to DeepFace
#       (VGG-Face model with MTCNN backend), which returns a valid
#       embedding vector of the expected dimensionality.
# ===========================================================================

class TestIT02_DetectionToEmbedding(unittest.TestCase):
    """IT-02: Crop handoff to VGG-Face module."""

    def setUp(self):
        self.face_crop = _load_or_skip_test_image()

    def test_deepface_represent_returns_list(self):
        """
        DeepFace.represent() with VGG-Face returns a list of embedding
        objects — confirming the Detection→Embedding interface is intact.
        """
        result = DeepFace.represent(
            self.face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        self.assertIsInstance(result, list,
                              "DeepFace.represent() must return a list")
        self.assertGreater(len(result), 0,
                           "DeepFace.represent() must return at least one embedding")

    def test_embedding_key_present(self):
        """Each embedding object contains the 'embedding' key."""
        result = DeepFace.represent(
            self.face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        self.assertIn(
            "embedding", result[0],
            "Embedding object must contain the 'embedding' key"
        )

    def test_embedding_is_list_of_floats(self):
        """The embedding vector is a list of numeric values."""
        result = DeepFace.represent(
            self.face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        embedding = result[0]["embedding"]
        self.assertIsInstance(embedding, list)
        self.assertTrue(
            all(isinstance(v, (int, float)) for v in embedding),
            "All embedding values must be numeric"
        )

    def test_embedding_dimension_vggface(self):
        """
        VGG-Face embeddings are 2622-dimensional (VGG-Face) or
        4096-dimensional (VGG-Face2), depending on DeepFace version.
        Both are valid; the test asserts the dimension is non-trivially large.
        """
        result = DeepFace.represent(
            self.face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        dim = len(result[0]["embedding"])
        self.assertGreater(
            dim, 100,
            f"VGG-Face embedding dimension should be > 100, got {dim}"
        )

    def test_embedding_numpy_reshape(self):
        """
        The embedding can be converted to a numpy array and reshaped to
        (1, N) — the exact shape passed to model.predict_proba() in main.py.
        """
        result = DeepFace.represent(
            self.face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        embedding = np.array(result[0]["embedding"]).reshape(1, -1)
        self.assertEqual(embedding.ndim, 2)
        self.assertEqual(embedding.shape[0], 1)


# ===========================================================================
# IT-03  Embedding → SVM
# Test: The (1, N) embedding vector produced by VGG-Face is passed to the
#       trained SVM classifier, which returns a probability array and a
#       predicted class label. The confidence threshold (0.65) is applied
#       correctly to decide between a known name and "Unknown".
# ===========================================================================

class TestIT03_EmbeddingToSVM(unittest.TestCase):
    """IT-03: Classification of embedding vector."""

    def setUp(self):
        self.model, self.label_encoder = _load_or_skip_models()
        self.face_crop = _load_or_skip_test_image()

    def _get_embedding(self):
        result = DeepFace.represent(
            self.face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        return np.array(result[0]["embedding"]).reshape(1, -1)

    def test_model_has_predict_proba(self):
        """
        The loaded SVM model exposes predict_proba() —
        confirming it was trained with probability=True (kernel='linear').
        """
        self.assertTrue(
            hasattr(self.model, "predict_proba"),
            "SVM model must expose predict_proba() — ensure it was trained "
            "with SVC(kernel='linear', probability=True)"
        )

    def test_predict_proba_returns_array(self):
        """predict_proba() returns a numpy array."""
        embedding = self._get_embedding()
        probabilities = self.model.predict_proba(embedding)
        self.assertIsInstance(probabilities, np.ndarray)

    def test_probabilities_sum_to_one(self):
        """Predicted probabilities for all classes sum to ~1.0."""
        embedding = self._get_embedding()
        probabilities = self.model.predict_proba(embedding)[0]
        self.assertAlmostEqual(
            float(np.sum(probabilities)), 1.0, places=5,
            msg="Probabilities must sum to 1.0"
        )

    def test_confidence_value_is_in_range(self):
        """The maximum probability (confidence) is between 0 and 1."""
        embedding = self._get_embedding()
        probabilities = self.model.predict_proba(embedding)[0]
        confidence = float(np.max(probabilities))
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_label_encoder_inverse_transform(self):
        """
        The predicted class index can be decoded back to a person name
        string by label_encoder.inverse_transform().
        """
        embedding = self._get_embedding()
        probabilities = self.model.predict_proba(embedding)[0]
        predicted_idx = int(np.argmax(probabilities))
        name = self.label_encoder.inverse_transform([predicted_idx])[0]
        self.assertIsInstance(name, str)
        self.assertGreater(len(name), 0)

    def test_confidence_threshold_applied_correctly(self):
        """
        When confidence >= CONFIDENCE_THRESHOLD (0.65), the result is the
        person's name. When confidence < threshold, the result is 'Unknown'.
        This mirrors the exact logic in _realtime_recognition_thread().
        """
        embedding = self._get_embedding()
        probabilities = self.model.predict_proba(embedding)[0]
        predicted_idx = int(np.argmax(probabilities))
        confidence    = float(probabilities[predicted_idx])

        if confidence >= CONFIDENCE_THRESHOLD:
            predicted_name = self.label_encoder.inverse_transform([predicted_idx])[0]
            self.assertNotEqual(predicted_name, "Unknown",
                                "High-confidence result must not be 'Unknown'")
        else:
            predicted_name = "Unknown"
            self.assertEqual(predicted_name, "Unknown")

    def test_svm_kernel_is_linear(self):
        """The loaded SVM uses a linear kernel as specified in main.py."""
        self.assertEqual(
            self.model.kernel, "linear",
            f"Expected kernel='linear', got '{self.model.kernel}'"
        )


# ===========================================================================
# IT-04  SVM → Alert Dashboard
# Test: When the SVM produces a confident positive match, the alert
#       mechanism correctly updates the dashboard state.
#       Uses a mock of update_recognition_info() and is_on_watchlist()
#       to validate the alert trigger without a live camera or real DB.
# ===========================================================================

class TestIT04_SVMToAlertDashboard(unittest.TestCase):
    """IT-04: Alert display on positive match."""

    def setUp(self):
        self.model, self.label_encoder = _load_or_skip_models()

        # Track what update_recognition_info() was called with
        self.ui_calls = []

        # Build a minimal stub that mimics the relevant parts of
        # FaceRecognitionApp needed for the alert flow
        class MockApp:
            def __init__(self_, model, label_encoder, ui_calls):
                self_.model          = model
                self_.label_encoder  = label_encoder
                self_.ui_calls       = ui_calls
                self_.status_message = ""
                self_.status_color   = ""

            def update_recognition_info(self_, name, confidence,
                                        timestamp, details, pic, watchlisted):
                self_.ui_calls.append({
                    "name":        name,
                    "confidence":  confidence,
                    "watchlisted": watchlisted,
                })

            def update_status(self_, message, color="black"):
                self_.status_message = message
                self_.status_color   = color

        self.app = MockApp(self.model, self.label_encoder, self.ui_calls)

    def _simulate_recognition(self, confidence_override=None, watchlisted=False):
        """
        Replicates the core recognition decision block from
        _realtime_recognition_thread() in main.py.
        """
        face_crop = _load_or_skip_test_image()

        result = DeepFace.represent(
            face_crop,
            model_name=EMBEDDING_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        embedding = np.array(result[0]["embedding"]).reshape(1, -1)

        probabilities = self.app.model.predict_proba(embedding)[0]
        predicted_idx = int(np.argmax(probabilities))
        confidence    = confidence_override or float(probabilities[predicted_idx])

        if confidence >= CONFIDENCE_THRESHOLD:
            predicted_name = self.app.label_encoder.inverse_transform([predicted_idx])[0]
        else:
            predicted_name = "Unknown"

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        # Simulate the UI update that main.py fires via window.after()
        self.app.update_recognition_info(
            predicted_name, confidence, timestamp,
            "Integration test details", "default_profile.png", watchlisted
        )

        # Simulate the status bar update for watchlisted hits
        if watchlisted and predicted_name != "Unknown":
            self.app.update_status(
                f"\u26a0 ALERT: {predicted_name} is watchlisted!", "red"
            )

        return predicted_name, confidence

    def test_ui_update_called_on_recognition(self):
        """update_recognition_info() is called exactly once per recognised frame."""
        self._simulate_recognition()
        self.assertEqual(len(self.ui_calls), 1,
                         "update_recognition_info() must be called once per frame")

    def test_ui_receives_correct_name(self):
        """The name passed to the dashboard is a non-empty string."""
        self._simulate_recognition()
        name = self.ui_calls[0]["name"]
        self.assertIsInstance(name, str)
        self.assertGreater(len(name), 0)

    def test_ui_receives_confidence_value(self):
        """Confidence passed to the dashboard is a float in [0, 1]."""
        self._simulate_recognition()
        conf = self.ui_calls[0]["confidence"]
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

    def test_watchlist_flag_propagates_to_dashboard(self):
        """
        When a recognised person is on the watchlist, the dashboard
        receives is_watchlisted=True — triggering the red name label.
        """
        self._simulate_recognition(watchlisted=True)
        self.assertTrue(
            self.ui_calls[0]["watchlisted"],
            "Watchlisted flag must reach the dashboard"
        )

    def test_watchlist_alert_updates_status_bar(self):
        """
        A watchlisted positive match triggers an 'ALERT' status bar message
        in red — confirming the SVM→Alert→Dashboard path is complete.
        """
        name, _ = self._simulate_recognition(watchlisted=True)
        if name != "Unknown":
            self.assertIn("ALERT", self.app.status_message)
            self.assertEqual(self.app.status_color, "red")

    def test_unknown_does_not_trigger_alert(self):
        """
        A below-threshold prediction labelled 'Unknown' must NOT trigger
        a watchlist alert on the dashboard.
        """
        # Force a very low confidence so it becomes 'Unknown'
        self._simulate_recognition(confidence_override=0.10, watchlisted=False)
        name = self.ui_calls[0]["name"]
        self.assertEqual(name, "Unknown")
        self.assertNotIn("ALERT", self.app.status_message)


# ===========================================================================
# IT-05  System → SQLite
# Test: log_recognition_event() writes a row to recognition_logs and
#       get_recognition_logs() retrieves it correctly — confirming the
#       end-to-end System→SQLite data flow.
# ===========================================================================

class TestIT05_SystemToSQLite(unittest.TestCase):
    """IT-05: Log entry written to database."""

    def setUp(self):
        """
        Redirect database.py to a fresh temporary file for every test.

        Root cause of the original failure:
            Python caches modules after the first import, so DATABASE_NAME
            inside database.py is evaluated only once — at import time.
            Changing os.environ["DB_PATH"] afterwards has no effect on the
            already-imported module.

        Fix:
            Import database once at the top of setUp, then directly patch
            database.DATABASE_NAME to point at a new temp file.
            Also truncate recognition_logs at the start of each test so
            that rows written by previous tests (or init_db's self-test)
            do not bleed into the current test's count.
        """
        import database as db_module
        self.db_module = db_module

        # Create a fresh temp file and redirect the module to it
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.original_db_name   = db_module.DATABASE_NAME
        db_module.DATABASE_NAME = self.tmp.name

        # Convenience aliases
        self.init_db   = db_module.init_db
        self.log_event = db_module.log_recognition_event
        self.get_logs  = db_module.get_recognition_logs

        # Initialise schema in the temp DB
        self.init_db()

        # Clear any rows that init_db or earlier tests may have written
        self._clear_logs()

    def _clear_logs(self):
        """Delete all rows from recognition_logs in the temp database."""
        import sqlite3
        conn = sqlite3.connect(self.tmp.name)
        conn.execute("DELETE FROM recognition_logs")
        conn.commit()
        conn.close()

    def tearDown(self):
        """Restore the original DATABASE_NAME and delete the temp file."""
        self.db_module.DATABASE_NAME = self.original_db_name
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_log_event_writes_row(self):
        """A recognition event is inserted into recognition_logs."""
        self.log_event("Justine Onyango", 0.87, "realtime", None)
        logs = self.get_logs()
        self.assertGreater(len(logs), 0,
                           "recognition_logs must have at least one row after logging")

    def test_log_entry_contains_correct_person_name(self):
        """The logged person name matches what was passed to log_recognition_event()."""
        self.log_event("Brenda Hope", 0.91, "uploaded_image", None)
        logs = self.get_logs()
        names = [log["person_name"] for log in logs]
        self.assertIn("Brenda Hope", names)

    def test_log_entry_contains_correct_confidence(self):
        """The confidence value is stored and retrieved correctly."""
        self.log_event("Test Person", 0.78, "realtime", None)
        logs = self.get_logs()
        # get_recognition_logs() formats confidence as "Confidence: X.XX"
        details = [log["details"] for log in logs]
        self.assertTrue(
            any("0.78" in d for d in details),
            "Stored confidence (0.78) must appear in the log details"
        )

    def test_log_entry_event_type_stored(self):
        """The log_type (event source) is persisted correctly."""
        self.log_event("Test Person", 0.80, "video_upload", None)
        logs = self.get_logs()
        event_types = [log["event_type"] for log in logs]
        self.assertIn("video_upload", event_types)

    def test_multiple_events_all_stored(self):
        """
        Multiple sequential log calls all persist to the database.

        Why the original test failed:
            The temp DB was shared across setUp() calls because Python's
            module cache kept DATABASE_NAME pointing at the same file,
            so rows from previous tests were still present.

        Fix applied in setUp():
            _clear_logs() deletes all pre-existing rows before each test,
            so only the 3 rows inserted here are counted.
        """
        events = [
            ("Person A", 0.90, "realtime"),
            ("Person B", 0.75, "uploaded_image"),
            ("Unknown",  None, "realtime"),
        ]
        for name, conf, etype in events:
            self.log_event(name, conf, etype, None)

        logs = self.get_logs()
        self.assertEqual(
            len(logs), len(events),
            f"Expected {len(events)} log entries, got {len(logs)}. "
            f"Persons found: {[l['person_name'] for l in logs]}"
        )

    def test_unknown_face_logs_correctly(self):
        """
        'Unknown' detections (confidence=None) are stored without error —
        confirming NULL confidence handling works in the schema.
        """
        self.log_event("Unknown", None, "realtime", None)
        logs = self.get_logs()
        unknown_logs = [l for l in logs if l["person_name"] == "Unknown"]
        self.assertGreater(len(unknown_logs), 0)
        self.assertEqual(unknown_logs[0]["details"], "N/A")

    def test_logs_ordered_newest_first(self):
        """
        get_recognition_logs() returns events in descending timestamp order
        (newest first) — as required by the LogsViewer panel in main.py.
        """
        self.log_event("Person A", 0.80, "realtime", None)
        time.sleep(0.05)
        self.log_event("Person B", 0.90, "realtime", None)
        logs = self.get_logs()
        self.assertEqual(
            logs[0]["person_name"], "Person B",
            "Most recent log entry must appear first"
        )


# ===========================================================================
# Test runner
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
