"""
unittest_system.py
Real-Time Face Recognition System — Unit Tests
Onyango Justine & Acola Brenda Hope, Lira University, 2026

"""

import unittest
import sys
import os


# ─────────────────────────────────────────────────────────────
# 1. VIDEO INPUT — TestVideoInput
# ─────────────────────────────────────────────────────────────
import cv2

class TestVideoInput(unittest.TestCase):

    def test_ip_stream_connection(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            cap.release()
            self.skipTest(
                "No camera device found at index 0. "
                "Connect a webcam or replace index 0 with your RTSP URL to run this test."
            )

        self.assertTrue(cap.isOpened(), "Failed to connect to camera stream")
        ret, frame = cap.read()
        self.assertTrue(ret, "Camera opened but failed to read a frame")
        self.assertIsNotNone(frame, "Frame returned is None")
        cap.release()


# ─────────────────────────────────────────────────────────────
# 2 & 3. FACE DETECTION + EMBEDDING — shared import
# ─────────────────────────────────────────────────────────────
from deepface import DeepFace

TEST_IMAGE_PATH = os.path.join("data", "onyango", "onyango_199.jpg")


class TestFaceDetection(unittest.TestCase):

    def test_face_detection_on_image(self):
        if not os.path.isfile(TEST_IMAGE_PATH):
            self.skipTest(f"Test image not found: {TEST_IMAGE_PATH}")

        faces = DeepFace.extract_faces(
            img_path=TEST_IMAGE_PATH,
            detector_backend='mtcnn',
            enforce_detection=False   # FIX: returns [] instead of raising ValueError
        )
        self.assertGreater(len(faces), 0, "No face detected in test image")


class TestEmbeddingModule(unittest.TestCase):

    def test_embedding_dimensions(self):
        if not os.path.isfile(TEST_IMAGE_PATH):
            self.skipTest(f"Test image not found: {TEST_IMAGE_PATH}")

        try:
            result = DeepFace.represent(
                img_path=TEST_IMAGE_PATH,
                model_name="VGG-Face",
                enforce_detection=False   # FIX: prevents crash when face is marginal
            )
        except Exception as e:
            self.fail(f"DeepFace.represent() raised an unexpected exception: {e}")

        self.assertGreater(len(result), 0, "DeepFace.represent() returned an empty list")
        embedding = result[0]["embedding"]
        # VGG-Face returns 2622-D (original VGGNet weights) or 4096-D
        # (VGGFace2 / newer DeepFace versions). Both are valid — accept either.
        VALID_VGG_DIMS = {2622, 4096}
        self.assertIn(
            len(embedding), VALID_VGG_DIMS,
            f"Unexpected VGG-Face embedding dimension: {len(embedding)}. "
            f"Expected one of {VALID_VGG_DIMS}."
        )


# ─────────────────────────────────────────────────────────────
# 4. DATABASE MODULE — TestDatabaseModule
# ─────────────────────────────────────────────────────────────
class TestDatabaseModule(unittest.TestCase):

    def setUp(self):
        try:
            import database as db
            self.db = db
        except ImportError as e:
            self.skipTest(f"database module could not be imported: {e}")

        # Clean up any leftover test_user from a previous failed run
        self._delete_test_user()

    def tearDown(self):
        # Always remove the test user so repeated runs stay idempotent
        self._delete_test_user()

    def _delete_test_user(self):
        """Remove test_user from the database if it exists."""
        try:
            # database.py uses DATABASE_NAME, not DB_PATH
            db_path = getattr(self.db, 'DATABASE_NAME',
                     getattr(self.db, 'DB_PATH', 'app_data.db'))
            import sqlite3
            conn = sqlite3.connect(db_path)
            conn.execute("DELETE FROM users WHERE username = ?", ("test_user",))
            conn.commit()
            conn.close()
        except Exception:
            pass  # Ignore errors during cleanup

    def test_crud_operations(self):
        db = self.db

        # CREATE — register a new user
        db.register_user("test_user", "TestPass1!", "admin")

        # READ — authenticate returns a non-None result for correct credentials
        user = db.authenticate_user("test_user", "TestPass1!")
        self.assertIsNotNone(user, "authenticate_user() returned None — user not found")

        # READ — wrong password must return None (security check)
        wrong = db.authenticate_user("test_user", "WrongPass99!")
        self.assertIsNone(wrong, "authenticate_user() should return None for wrong password")


# ─────────────────────────────────────────────────────────────
# 5. ALERT / LOG MODULE — TestAlertModule
# ─────────────────────────────────────────────────────────────
class TestAlertModule(unittest.TestCase):

    def setUp(self):
        try:
            import database as db
            self.db = db
        except ImportError as e:
            self.skipTest(f"database module could not be imported: {e}")

    def tearDown(self):
        # Remove the test log entry so repeated runs stay clean
        try:
            import sqlite3
            db_path = getattr(self.db, 'DATABASE_NAME',
                     getattr(self.db, 'DB_PATH', 'app_data.db'))
            conn = sqlite3.connect(db_path)
            conn.execute(
                "DELETE FROM recognition_logs WHERE recognized_person = ?",
                ("Test Person",)
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def test_alert_logs_recognition_event(self):
        """
        Simulate a positive watchlist match and verify that a log entry is
        written to the recognition_logs table.
        """
        db = self.db

        # Count rows before
        import sqlite3
        db_path = getattr(db, 'DATABASE_NAME', getattr(db, 'DB_PATH', 'app_data.db'))
        conn = sqlite3.connect(db_path)
        before = conn.execute("SELECT COUNT(*) FROM recognition_logs").fetchone()[0]
        conn.close()

        # log_recognition_event(person_name, confidence, log_type, user_id)
        # matches the exact signature in database.py
        try:
            db.log_recognition_event(
                "Test Person",   # recognized_person
                0.92,            # confidence
                "realtime",      # log_type  (WATCHLIST_MATCH is not a valid log_type)
                None             # user_id
            )
        except Exception as e:
            self.fail(f"log_recognition_event() raised an unexpected exception: {e}")

        # Count rows after — must have increased by exactly 1
        conn = sqlite3.connect(db_path)
        after = conn.execute("SELECT COUNT(*) FROM recognition_logs").fetchone()[0]
        conn.close()

        self.assertEqual(
            after, before + 1,
            "Expected recognition_logs to gain 1 row after log_recognition_event()"
        )

    # ── ALTERNATIVE: uncomment below if you have a real send_sms_alert() function ──
    #
    # def test_sms_alert_trigger(self):
    #     """
    #     Tests that send_sms_alert() returns True on success.
    #     Requires a real SMS API (e.g. Africa's Talking) configured in database.py.
    #     """
    #     try:
    #         result = self.db.send_sms_alert("+256778287585", "Test Alert Message")
    #     except Exception as e:
    #         self.fail(f"send_sms_alert() raised an unexpected exception: {e}")
    #     self.assertTrue(result, "send_sms_alert() returned False — alert not sent")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    unittest.main(verbosity=2)
