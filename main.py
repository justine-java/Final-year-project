"""
main.py
========
Main application file for Black_At_Face_Systems.
Handles the GUI (Tkinter), camera feed, DeepFace recognition,
dataset capture, model training, admin panel, and alerts.

"""

import tkinter as tk
from tkinter import messagebox, scrolledtext, Menu, PhotoImage
from tkinter import filedialog
from tkinter import ttk
import cv2
import os
import queue
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
from deepface import DeepFace
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import pickle
import threading
import time

from database import (
    init_db, authenticate_user, register_user, get_all_users,
    update_user_role, delete_user, save_person_data, get_person_data,
    get_recognition_logs, log_recognition_event, get_all_person_names,
    add_to_watchlist, remove_from_watchlist, is_on_watchlist, get_watchlist,
    trigger_alerts
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR                  = 'data'
MODEL_SAVE_PATH           = 'face_recognition_model.pkl'
LABEL_ENCODER_SAVE_PATH   = 'label_encoder.pkl'
DEFAULT_PROFILE_IMAGE     = 'default_profile.png'
LOGO_PATH                 = 'logo.png'

DETECTOR_BACKEND          = 'mtcnn'     #dlib, retinaface, etc
EMBEDDING_MODEL           = "VGG-Face"  #FaceNet, Dlib, Bu

# Confidence threshold — predictions below this are labelled "Unknown"
CONFIDENCE_THRESHOLD      = 0.65

# ---------------------------------------------------------------------------
# UI Styles
# ---------------------------------------------------------------------------

FONT_FAMILY        = "Arial"
HEADER_FONT_SIZE   = 16
BODY_FONT_SIZE     = 12
BUTTON_FONT_SIZE   = 14
STATUS_FONT_SIZE   = 10

PRIMARY_COLOR       = "#4CAF50"
PRIMARY_HOVER_COLOR = "#45a049"
ACCENT_COLOR        = "#2196F3"
ACCENT_HOVER_COLOR  = "#1976D2"
DANGER_COLOR        = "#F44336"
DANGER_HOVER_COLOR  = "#D32F2F"
UPLOAD_COLOR        = "#FFC107"
UPLOAD_HOVER_COLOR  = "#FFA000"
VIDEO_COLOR         = "#9C27B0"
VIDEO_HOVER_COLOR   = "#7B1FA2"
WATCHLIST_COLOR     = "#FF5722"
WATCHLIST_HOVER_COLOR = "#E64A19"

BACKGROUND_COLOR   = "#F0F2F5"
FRAME_BG_COLOR     = "#FFFFFF"
TEXT_COLOR         = "#FFFFFF"
LABEL_TEXT_COLOR   = "#333333"


# ---------------------------------------------------------------------------
# Dummy image creation
# ---------------------------------------------------------------------------

def create_dummy_images():
    """
    Creates placeholder images for DEFAULT_PROFILE_IMAGE and LOGO_PATH
    if they do not already exist on disk.
    """
    if not os.path.exists(DEFAULT_PROFILE_IMAGE):
        try:
            img  = Image.new('RGB', (100, 100), color='gray')
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype(FONT_FAMILY, 15)
            except IOError:
                font = ImageFont.load_default()
            draw.text((10, 40), "No Image", fill="white", font=font)
            img.save(DEFAULT_PROFILE_IMAGE)
            print(f"Created default profile image: {DEFAULT_PROFILE_IMAGE}")
        except Exception as e:
            print(f"Error creating default profile image: {e}")

    if not os.path.exists(LOGO_PATH):
        try:
            img  = Image.new('RGB', (300, 100), color='#4CAF50')
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype(FONT_FAMILY, 30)
            except IOError:
                font = ImageFont.load_default()
            draw.text((10, 30), "Black_At_Face_Systems", fill="white", font=font)
            img.save(LOGO_PATH)
            print(f"Created dummy logo image: {LOGO_PATH}")
        except Exception as e:
            print(f"Error creating dummy logo image: {e}")


create_dummy_images()


def apply_clahe(frame):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalisation) in
    LAB colour space to normalise lighting across video frames.

    Enhances only the L (Lightness) channel, preserving colour information.
    clipLimit=2.0  -- prevents noise amplification in uniform/flat regions.
    tileGridSize=(8,8) -- applies local contrast enhancement across 8x8 tiles.

    Called before face detection and embedding extraction so that both
    Haar Cascade and VGG-Face receive a consistently lit input image,
    improving recognition accuracy under poor or uneven lighting conditions.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    lab_merged = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)

# ---------------------------------------------------------------------------
# LoginWindow
# ---------------------------------------------------------------------------

class LoginWindow(tk.Toplevel):
    """
    Modal login/registration window shown before the main app launches.
    """

    def __init__(self, parent_root, app_instance_callback):
        super().__init__(parent_root)
        self.parent_root          = parent_root
        self.app_instance_callback = app_instance_callback

        self.resizable(False, False)
        self.grab_set()
        self.configure(bg=BACKGROUND_COLOR)

        self.logo_image_tk_login = None
        self.icon_tk             = None

        self.set_window_icon()
        self.load_login_logo()

        self.content_frame = tk.Frame(self, bg=BACKGROUND_COLOR, padx=20, pady=20)
        self.content_frame.pack(expand=True, fill="both")

        self.show_login_panel()

        self.update_idletasks()
        w, h   = self.winfo_width(), self.winfo_height()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    # ------------------------------------------------------------------
    # Logo / icon helpers
    # ------------------------------------------------------------------

    def load_login_logo(self):
        if os.path.exists(LOGO_PATH):
            try:
                img = Image.open(LOGO_PATH)
                img.thumbnail((200, 70), Image.Resampling.LANCZOS)
                self.logo_image_tk_login = ImageTk.PhotoImage(img)
            except Exception as e:
                print(f"Warning: Could not load login logo: {e}")

    def set_window_icon(self):
        try:
            img = Image.open(LOGO_PATH).resize((64, 64), Image.Resampling.LANCZOS)
            self.icon_tk = ImageTk.PhotoImage(img)
            self.iconphoto(True, self.icon_tk)
        except Exception as e:
            print(f"Warning: Could not set window icon: {e}")

    # ------------------------------------------------------------------
    # Panel helpers
    # ------------------------------------------------------------------

    def _clear_content_frame(self):
        """
            Destroy every widget inside content_frame; facilitate switch between login and register panel.
            Instead of creating two separate windows, it clears the frame and rebuilds it with different widgets.
        """
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    def _apply_hover_effect(self, button, normal_bg, hover_bg):
        button.bind("<Enter>", lambda e: button.config(bg=hover_bg))
        button.bind("<Leave>", lambda e: button.config(bg=normal_bg))

    # ------------------------------------------------------------------
    # Login panel
    # ------------------------------------------------------------------

    def show_login_panel(self):
        self.title("Login to Black_At_Face_Systems")
        self._clear_content_frame()

        if self.logo_image_tk_login:
            tk.Label(self.content_frame, image=self.logo_image_tk_login,
                     bg=BACKGROUND_COLOR).pack(pady=(0, 20))
        else:
            tk.Label(self.content_frame, text="Login to Black_At_Face_Systems",
                     font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                     bg=BACKGROUND_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 20))

        uf = tk.Frame(self.content_frame, bg=BACKGROUND_COLOR)
        uf.pack(pady=5, fill="x", padx=20)
        tk.Label(uf, text="Username:", font=(FONT_FAMILY, BODY_FONT_SIZE),
                 bg=BACKGROUND_COLOR, fg=LABEL_TEXT_COLOR).pack(side="left")
        self.username_entry = tk.Entry(uf, bd=2, relief=tk.FLAT, bg="#e0e0e0",
                                       font=(FONT_FAMILY, BODY_FONT_SIZE), width=30)
        self.username_entry.pack(side="right", expand=True, fill="x", padx=5)
        self.username_entry.bind("<Return>", lambda e: self.password_entry.focus_set())

        pf = tk.Frame(self.content_frame, bg=BACKGROUND_COLOR)
        pf.pack(pady=5, fill="x", padx=20)
        tk.Label(pf, text="Password:", font=(FONT_FAMILY, BODY_FONT_SIZE),
                 bg=BACKGROUND_COLOR, fg=LABEL_TEXT_COLOR).pack(side="left")
        self.password_entry = tk.Entry(pf, show="*", bd=2, relief=tk.FLAT, bg="#e0e0e0",
                                       font=(FONT_FAMILY, BODY_FONT_SIZE), width=30)
        self.password_entry.pack(side="right", expand=True, fill="x", padx=5)
        self.password_entry.bind("<Return>", lambda e: self._authenticate_and_login())

        btn = tk.Button(self.content_frame, text="Login",
                        command=self._authenticate_and_login,
                        font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
                        bg=PRIMARY_COLOR, fg=TEXT_COLOR,
                        activebackground=PRIMARY_HOVER_COLOR, bd=0, relief=tk.RAISED)
        btn.pack(pady=10)
        self._apply_hover_effect(btn, PRIMARY_COLOR, PRIMARY_HOVER_COLOR)

        reg_btn = tk.Button(self.content_frame, text="Register New User",
                            command=self.show_register_panel,
                            font=(FONT_FAMILY, BODY_FONT_SIZE),
                            fg=ACCENT_COLOR, bg=BACKGROUND_COLOR, bd=0,
                            relief=tk.FLAT, cursor="hand2")
        reg_btn.pack(pady=5)

    def _authenticate_and_login(self):
        username = self.username_entry.get().strip()
        password = self.password_entry.get()

        if not username or not password:
            messagebox.showerror("Error", "Please enter both username and password.", parent=self)
            return

        user_info = authenticate_user(username, password)
        if user_info:
            messagebox.showinfo("Login Success", f"Welcome, {user_info['username']}!", parent=self)
            self.destroy()
            self.app_instance_callback(user_info)
        else:
            messagebox.showerror("Login Failed", "Invalid username or password.", parent=self)

    # ------------------------------------------------------------------
    # Register panel
    # ------------------------------------------------------------------

    def show_register_panel(self):
        self.title("Register With Black_At_Face_Systems")
        self._clear_content_frame()

        tk.Label(self.content_frame, text="Register New User",
                 font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                 bg=BACKGROUND_COLOR, fg=ACCENT_COLOR).pack(pady=(0, 10))

        fields = [
            ("Username:",          "reg_username_entry",         False),
            ("Password:",          "reg_password_entry",         True),
            ("Confirm Password:",  "reg_confirm_password_entry", True),
        ]
        for label_text, attr, is_password in fields:
            f = tk.Frame(self.content_frame, bg=BACKGROUND_COLOR)
            f.pack(pady=5, fill="x", padx=20)
            tk.Label(f, text=label_text, font=(FONT_FAMILY, BODY_FONT_SIZE),
                     bg=BACKGROUND_COLOR, fg=LABEL_TEXT_COLOR).pack(side="left")
            entry = tk.Entry(f, show="*" if is_password else "",
                             bd=2, relief=tk.FLAT, bg="#e0e0e0",
                             font=(FONT_FAMILY, BODY_FONT_SIZE), width=30)
            entry.pack(side="right", expand=True, fill="x", padx=5)
            setattr(self, attr, entry)

        role_frame = tk.Frame(self.content_frame, bg=BACKGROUND_COLOR)
        role_frame.pack(pady=5, fill="x", padx=20)
        tk.Label(role_frame, text="Role:", font=(FONT_FAMILY, BODY_FONT_SIZE),
                 bg=BACKGROUND_COLOR, fg=LABEL_TEXT_COLOR).pack(side="left")
        self.reg_role_var = tk.StringVar(value="user")
        role_options = ["user", "data_entry"]
        role_menu = tk.OptionMenu(role_frame, self.reg_role_var, *role_options)
        role_menu.config(font=(FONT_FAMILY, BODY_FONT_SIZE), bg="#e0e0e0",
                         fg=LABEL_TEXT_COLOR, relief=tk.FLAT, bd=2,
                         highlightthickness=0, width=27)
        role_menu["menu"].config(font=(FONT_FAMILY, BODY_FONT_SIZE),
                                 bg=FRAME_BG_COLOR, fg=LABEL_TEXT_COLOR)
        role_menu.pack(side="right", expand=True, fill="x", padx=5)

        reg_btn = tk.Button(self.content_frame, text="Register",
                            command=self._register_new_user,
                            font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
                            bg=PRIMARY_COLOR, fg=TEXT_COLOR,
                            activebackground=PRIMARY_HOVER_COLOR, bd=0, relief=tk.RAISED)
        reg_btn.pack(pady=5)
        self._apply_hover_effect(reg_btn, PRIMARY_COLOR, PRIMARY_HOVER_COLOR)

        back_btn = tk.Button(self.content_frame, text="Back to Login",
                             command=self.show_login_panel,
                             font=(FONT_FAMILY, BODY_FONT_SIZE),
                             fg=ACCENT_COLOR, bg=BACKGROUND_COLOR, bd=0,
                             relief=tk.FLAT, cursor="hand2")
        back_btn.pack(pady=5)

    def _validate_password_strength(self, password):
        if len(password) < 8:
            return False, "Password must be at least 8 characters long."
        if not any(c.isupper() for c in password):
            return False, "Password must contain at least one uppercase letter."
        if not any(c.islower() for c in password):
            return False, "Password must contain at least one lowercase letter."
        if not any(c.isdigit() for c in password):
            return False, "Password must contain at least one digit."
        return True, ""

    def _register_new_user(self):
        username         = self.reg_username_entry.get().strip()
        password         = self.reg_password_entry.get()
        confirm_password = self.reg_confirm_password_entry.get()
        role             = self.reg_role_var.get()

        if not username or not password or not confirm_password:
            messagebox.showerror("Error", "All fields are required.", parent=self)
            return
        if password != confirm_password:
            messagebox.showerror("Error", "Passwords do not match.", parent=self)
            return

        ok, msg = self._validate_password_strength(password)
        if not ok:
            messagebox.showerror("Weak Password", msg, parent=self)
            return

        try:
            if register_user(username, password, role):
                messagebox.showinfo("Success",
                                    f"User '{username}' registered successfully.", parent=self)
                self.show_login_panel()
            else:
                messagebox.showerror("Error",
                                     f"Registration failed. '{username}' may already exist.",
                                     parent=self)
        except Exception as e:
            messagebox.showerror("Database Error",
                                 f"An error occurred during registration: {e}", parent=self)

    def _on_closing(self):
        if messagebox.askokcancel("Exit", "Exit the application?", parent=self):
            self.parent_root.destroy()


# ---------------------------------------------------------------------------
# FaceRecognitionApp
# ---------------------------------------------------------------------------

class FaceRecognitionApp:
    """
    Main application window. Handles:
    - Dataset capture (camera → disk)
    - Model training (DeepFace embeddings + SVM)
    - Real-time face recognition with watchlist alerts
    - Uploaded image recognition
    - Video file recognition
    - Admin panel, watchlist panel, and logs viewer
    """

    def __init__(self, window, user_info):
        self.window = window
        self.window.title("Black_At_Face_Systems - Face Recognition")
        self.window.configure(bg=BACKGROUND_COLOR)
        self.window.resizable(True, True)

        self.current_user = user_info
        self.user_id      = user_info['id']   if user_info else None
        self.user_role    = user_info['role'] if user_info else 'guest'

        # Camera / thread state
        self.cap              = None
        self.is_capturing     = False
        self.is_recognizing   = False
        self.is_processing_video = False
        self.lock             = threading.Lock() #Prevents multiple threads from accessing the same data at same time

        self.frame_queue = queue.Queue(maxsize=1) #Bridges between camera thread and UI: Controls display on frames

        # Recognition state
        self.current_recognized_person = "None"
        self.recognition_confidence    = 0.0
        self.recognition_timestamp     = ""
        self.last_logged_person        = None #Prevents duplicate entries per minute during live recognition

        # Dataset capture state
        self.capture_count           = 0
        self.target_capture_count    = 200
        self.person_name_for_dataset = ""

        # Model
        self.model         = None
        self.label_encoder = None

        # Threads
        self.dataset_thread     = None
        self.recognition_thread = None
        self.video_thread       = None

        # Tk image references
        self.icon_tk               = None
        self.profile_image_tk      = None
        self.logo_image_tk_display = None

        self.load_window_icon()
        self.init_ui()
        self.load_models_on_startup()

        self.window.update_idletasks()
        w, h   = self.window.winfo_width(), self.window.winfo_height()
        sw, sh = self.window.winfo_screenwidth(), self.window.winfo_screenheight()
        self.window.geometry(f'{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}')

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    # ------------------------------------------------------------------
    # Startup helpers
    # ------------------------------------------------------------------

    def load_window_icon(self):
        try:
            img = Image.open(LOGO_PATH).resize((64, 64), Image.Resampling.LANCZOS)
            self.icon_tk = ImageTk.PhotoImage(img)
            self.window.iconphoto(True, self.icon_tk)
        except Exception as e:
            print(f"Warning: Could not load window icon: {e}")

    def load_models_on_startup(self):
        self.update_status("Loading models...", "blue")
        try:
            if os.path.exists(MODEL_SAVE_PATH) and os.path.exists(LABEL_ENCODER_SAVE_PATH):
                with open(MODEL_SAVE_PATH, 'rb') as f:
                    self.model = pickle.load(f)
                with open(LABEL_ENCODER_SAVE_PATH, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                self.update_status("Models loaded successfully.", "green")
                self.recognize_button.config(state=tk.NORMAL)
                self.upload_button.config(state=tk.NORMAL)
                self.upload_video_button.config(state=tk.NORMAL)
            else:
                self.update_status("No pre-trained model found. Capture dataset and train.", "orange")
                self.recognize_button.config(state=tk.DISABLED)
                self.upload_button.config(state=tk.DISABLED)
                self.upload_video_button.config(state=tk.DISABLED)
        except Exception as e:
            self.update_status(f"Error loading models: {e}", "red")
            messagebox.showerror("Model Load Error", f"Failed to load models: {e}. Please retrain.")
            self.recognize_button.config(state=tk.DISABLED)
            self.upload_button.config(state=tk.DISABLED)
            self.upload_video_button.config(state=tk.DISABLED)

    def _start_train_model_thread(self):
        """
        Launches train_model() in a background thread so the main thread
        stays free during training — preventing the window from freezing
        and showing 'Not Responding'.
        """
        training_thread = threading.Thread(
            target=self.train_model,
            daemon=True
        )
        training_thread.start()

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _apply_hover_effect(self, button, normal_bg, hover_bg):
        button.bind("<Enter>", lambda e: button.config(bg=hover_bg))
        button.bind("<Leave>", lambda e: button.config(bg=normal_bg))

    def update_status(self, message, color="black"):
        self.window.after(0, lambda: self.status_bar.config(text=message, fg=color))

    def load_profile_image(self, path):
        if path and os.path.exists(path):
            try:
                img = Image.open(path).resize((100, 100), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(img)
            except Exception as e:
                print(f"Error loading profile image {path}: {e}")
        return self._create_placeholder_profile_image()

    def _create_placeholder_profile_image(self):
        img  = Image.new('RGB', (100, 100), color='gray')
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype(FONT_FAMILY, 15)
        except IOError:
            font = ImageFont.load_default()
        draw.text((10, 40), "No Image", fill="white", font=font)
        return ImageTk.PhotoImage(img)

    def update_recognition_info(self, person_name="None", confidence=0.0,
                                timestamp="", details="",
                                profile_pic_path=DEFAULT_PROFILE_IMAGE,
                                is_watchlisted=False):
        """
        Refreshes the recognition panel. If is_watchlisted is True,
        the person name label turns red to draw attention.
        """
        name_color = "#CC0000" if is_watchlisted else "#000000"
        self.recognized_person_label.config(text=person_name, fg=name_color)
        self.confidence_label.config(
            text=f"{confidence:.2f}" if confidence is not None else "N/A"
        )
        self.timestamp_label.config(text=timestamp)

        self.details_text.config(state=tk.NORMAL)
        self.details_text.delete(1.0, tk.END)
        self.details_text.insert(tk.END, details)
        if is_watchlisted:
            self.details_text.insert(tk.END, "\n⚠ WATCHLISTED — ALERT TRIGGERED")
        self.details_text.config(state=tk.DISABLED)

        self.profile_image_tk = self.load_profile_image(profile_pic_path)
        self.profile_pic_label.config(image=self.profile_image_tk)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def init_ui(self):
        self.main_frame = tk.Frame(self.window, bg=BACKGROUND_COLOR)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        for col, weight in enumerate([1, 2]):
            self.main_frame.grid_columnconfigure(col, weight=weight)
        for row, weight in enumerate([0, 1, 0, 1, 0]):
            self.main_frame.grid_rowconfigure(row, weight=weight)

        # Logo
        if os.path.exists(LOGO_PATH):
            try:
                logo_img = Image.open(LOGO_PATH)
                logo_img.thumbnail((300, 100), Image.Resampling.LANCZOS)
                self.logo_image_tk_display = ImageTk.PhotoImage(logo_img)
                tk.Label(self.main_frame, image=self.logo_image_tk_display,
                         bg=BACKGROUND_COLOR).grid(row=0, column=0, padx=5, pady=5, sticky="nw")
            except Exception:
                tk.Label(self.main_frame, text="Black_At_Face_Systems",
                         font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                         bg=BACKGROUND_COLOR, fg=PRIMARY_COLOR).grid(
                    row=0, column=0, padx=5, pady=5, sticky="nw")
        else:
            tk.Label(self.main_frame, text="Black_At_Face_Systems",
                     font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                     bg=BACKGROUND_COLOR, fg=PRIMARY_COLOR).grid(
                row=0, column=0, padx=5, pady=5, sticky="nw")

        tk.Label(self.main_frame,
                 text=f"Logged in as: {self.current_user['username']} ({self.user_role})",
                 font=(FONT_FAMILY, STATUS_FONT_SIZE + 2),
                 bg=BACKGROUND_COLOR, fg="#555555").grid(
            row=0, column=1, padx=5, pady=5, sticky="ne")

        # --- Personal Information form ---
        input_frame = tk.LabelFrame(self.main_frame, text="Personal Information",
                                    font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                                    padx=15, pady=15, bg=FRAME_BG_COLOR,
                                    fg=PRIMARY_COLOR, bd=2, relief=tk.GROOVE)
        input_frame.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        input_frame.grid_columnconfigure(1, weight=1)

        field_defs = [
            ("Full Name:",      "full_name_entry"),
            ("Age:",            "age_entry"),
            ("Place of Birth:", "pob_entry"),
            ("Address:",        "address_entry"),
        ]
        for row_idx, (label_text, attr) in enumerate(field_defs):
            tk.Label(input_frame, text=label_text,
                     font=(FONT_FAMILY, BODY_FONT_SIZE),
                     bg=FRAME_BG_COLOR, fg=LABEL_TEXT_COLOR).grid(
                column=0, row=row_idx, sticky="w", pady=5)
            entry = tk.Entry(input_frame, width=40, bd=2,
                             font=(FONT_FAMILY, BODY_FONT_SIZE),
                             relief=tk.FLAT, bg="#e0e0e0")
            entry.grid(column=1, row=row_idx, sticky="ew", padx=5, pady=5)
            setattr(self, attr, entry)

        # --- Control Buttons ---
        button_frame = tk.Frame(self.main_frame, padx=10, pady=10, bg=BACKGROUND_COLOR)
        button_frame.grid(row=2, column=0, padx=10, pady=10, sticky="ew")
        for col in range(5):
            button_frame.grid_columnconfigure(col, weight=1)

        self.capture_button = tk.Button(
            button_frame, text="Capture Dataset",
            font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
            bg=PRIMARY_COLOR, fg=TEXT_COLOR,
            command=self.start_capture_dataset,
            activebackground=PRIMARY_HOVER_COLOR, bd=0, relief=tk.RAISED)
        self.capture_button.grid(column=0, row=0, padx=5, pady=5, sticky="ew")
        self._apply_hover_effect(self.capture_button, PRIMARY_COLOR, PRIMARY_HOVER_COLOR)

        self.recognize_button = tk.Button(
            button_frame, text="Start Recognition",
            font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
            bg=ACCENT_COLOR, fg=TEXT_COLOR,
            command=self.start_realtime_recognition,
            activebackground=ACCENT_HOVER_COLOR, bd=0, relief=tk.RAISED)
        self.recognize_button.grid(column=1, row=0, padx=5, pady=5, sticky="ew")
        self._apply_hover_effect(self.recognize_button, ACCENT_COLOR, ACCENT_HOVER_COLOR)

        self.upload_button = tk.Button(
            button_frame, text="Upload Image",
            font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
            bg=UPLOAD_COLOR, fg=TEXT_COLOR,
            command=self.upload_image_for_recognition,
            activebackground=UPLOAD_HOVER_COLOR, bd=0, relief=tk.RAISED)
        self.upload_button.grid(column=2, row=0, padx=5, pady=5, sticky="ew")
        self._apply_hover_effect(self.upload_button, UPLOAD_COLOR, UPLOAD_HOVER_COLOR)

        # NEW: Video upload button
        self.upload_video_button = tk.Button(
            button_frame, text="Upload Video",
            font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
            bg=VIDEO_COLOR, fg=TEXT_COLOR,
            command=self.upload_video_for_recognition,
            activebackground=VIDEO_HOVER_COLOR, bd=0, relief=tk.RAISED)
        self.upload_video_button.grid(column=3, row=0, padx=5, pady=5, sticky="ew")
        self._apply_hover_effect(self.upload_video_button, VIDEO_COLOR, VIDEO_HOVER_COLOR)

        self.stop_button = tk.Button(
            button_frame, text="Stop All",
            font=(FONT_FAMILY, BUTTON_FONT_SIZE, "bold"),
            bg=DANGER_COLOR, fg=TEXT_COLOR,
            command=self.stop_all_processes,
            activebackground=DANGER_HOVER_COLOR, bd=0, relief=tk.RAISED,
            state=tk.DISABLED)
        self.stop_button.grid(column=4, row=0, padx=5, pady=5, sticky="ew")
        self._apply_hover_effect(self.stop_button, DANGER_COLOR, DANGER_HOVER_COLOR)

        # RBAC for capture button
        if self.user_role not in ('admin', 'data_entry'):
            self.capture_button.config(state=tk.DISABLED)

        # --- Recognition info panel ---
        rif = tk.LabelFrame(self.main_frame, text="Current Recognition",
                            font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                            padx=15, pady=15, bg=FRAME_BG_COLOR,
                            fg=ACCENT_COLOR, bd=2, relief=tk.GROOVE)
        rif.grid(row=3, column=0, padx=10, pady=10, sticky="nsew")
        rif.grid_columnconfigure(2, weight=1)

        self.profile_image_tk = self.load_profile_image(DEFAULT_PROFILE_IMAGE)
        self.profile_pic_label = tk.Label(rif, image=self.profile_image_tk,
                                          bg=FRAME_BG_COLOR, bd=1, relief=tk.SOLID)
        self.profile_pic_label.grid(row=0, column=0, rowspan=4, padx=10, pady=10, sticky="n")

        for row_idx, label_text in enumerate(
                ["Recognized Person:", "Confidence:", "Timestamp:", "Details:"]):
            tk.Label(rif, text=label_text,
                     font=(FONT_FAMILY, BODY_FONT_SIZE, "bold"),
                     bg=FRAME_BG_COLOR, fg=LABEL_TEXT_COLOR).grid(
                row=row_idx, column=1, sticky="w", pady=2)

        self.recognized_person_label = tk.Label(
            rif, text="None", font=(FONT_FAMILY, BODY_FONT_SIZE),
            bg=FRAME_BG_COLOR, fg="#000000", anchor="w")
        self.recognized_person_label.grid(row=0, column=2, sticky="ew", pady=2, padx=5)

        self.confidence_label = tk.Label(
            rif, text="N/A", font=(FONT_FAMILY, BODY_FONT_SIZE),
            bg=FRAME_BG_COLOR, fg="#000000", anchor="w")
        self.confidence_label.grid(row=1, column=2, sticky="ew", pady=2, padx=5)

        self.timestamp_label = tk.Label(
            rif, text="N/A", font=(FONT_FAMILY, BODY_FONT_SIZE),
            bg=FRAME_BG_COLOR, fg="#000000", anchor="w")
        self.timestamp_label.grid(row=2, column=2, sticky="ew", pady=2, padx=5)

        self.details_text = scrolledtext.ScrolledText(
            rif, height=5, wrap=tk.WORD, state=tk.DISABLED,
            bg="#e0e0e0", font=(FONT_FAMILY, BODY_FONT_SIZE), bd=0, relief=tk.FLAT)
        self.details_text.grid(row=3, column=2, sticky="nsew", pady=2, padx=5)

        # --- Live Camera Feed ---
        video_frame = tk.LabelFrame(self.main_frame, text="    Live Camera / Video Feed    ",
                                    font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                                    padx=10, pady=10, bg=FRAME_BG_COLOR,
                                    fg=PRIMARY_COLOR, bd=2, relief=tk.GROOVE, labelanchor="n")
        video_frame.grid(row=1, column=1, rowspan=3, padx=10, pady=10, sticky="nsew")
        video_frame.grid_rowconfigure(0, weight=1)
        video_frame.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(video_frame, bg="black",
                                    text="Live Camera / Video Feed", fg="white",
                                    font=(FONT_FAMILY, HEADER_FONT_SIZE))
        self.video_label.pack(fill="both", expand=True)

        # Status bar
        self.status_bar = tk.Label(self.window, text="Ready", bd=1,
                                   relief=tk.SUNKEN, anchor=tk.W,
                                   font=(FONT_FAMILY, STATUS_FONT_SIZE),
                                   bg="#dddddd", fg="#333333")
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.update_recognition_info()

        # --- Menu bar ---
        self.menu_bar = Menu(self.window)
        self.window.config(menu=self.menu_bar)

        file_menu = Menu(self.menu_bar, tearoff=0)
        self.menu_bar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Model", command=self.load_models_on_startup)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing)

        admin_menu = Menu(self.menu_bar, tearoff=0)
        self.menu_bar.add_cascade(label="Admin", menu=admin_menu)
        admin_menu.add_command(label="Manage Users",          command=self.open_admin_panel)
        admin_menu.add_command(label="Manage Watchlist",      command=self.open_watchlist_panel)
        admin_menu.add_command(label="View Recognition Logs", command=self.show_recognition_logs)
        if self.user_role != 'admin':
            self.menu_bar.entryconfig("Admin", state=tk.DISABLED)

        help_menu = Menu(self.menu_bar, tearoff=0)
        self.menu_bar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about_dialog)

    # ------------------------------------------------------------------
    # Dataset capture
    # ------------------------------------------------------------------

    def start_capture_dataset(self):
        if self.user_role not in ('admin', 'data_entry'):
            messagebox.showerror("Permission Denied",
                                 "You do not have permission to capture datasets.",
                                 parent=self.window)
            return

        if self.is_capturing:
            messagebox.showwarning("Warning", "Already capturing dataset.", parent=self.window)
            return

        person_name = self.full_name_entry.get().strip()
        age_str     = self.age_entry.get().strip()
        pob         = self.pob_entry.get().strip()
        address     = self.address_entry.get().strip()

        if not person_name:
            messagebox.showerror("Input Error", "Please enter a full name.", parent=self.window)
            return

        age = None
        if age_str:
            if not age_str.isdigit():
                messagebox.showerror("Input Error", "Age must be a whole number.", parent=self.window)
                return
            age = int(age_str)

        self.person_name_for_dataset = person_name
        dataset_path = os.path.join(DATA_DIR, person_name)
        os.makedirs(dataset_path, exist_ok=True)

        existing = get_person_data(person_name)
        if existing:
            if not messagebox.askyesno("Person Exists",
                                       f"'{person_name}' already exists. Add more images?",
                                       parent=self.window):
                self.update_status("Dataset capture cancelled.", "gray")
                return
        else:
            messagebox.showinfo("New Person",
                                f"New person '{person_name}' will be added.", parent=self.window)

        self.is_capturing     = True
        self.is_recognizing   = False
        self.capture_count    = 0
        self._disable_buttons_for_active_process()

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera.", parent=self.window)
            self.stop_all_processes()
            return

        self.dataset_thread = threading.Thread(
            target=self._capture_dataset_thread,
            args=(dataset_path, person_name, age, pob, address),
            daemon=True
        )
        self.dataset_thread.start()
        self.update_status(
            f"Capturing dataset for {person_name} (0/{self.target_capture_count})...", "blue")
        self._update_frame()

    def _capture_dataset_thread(self, dataset_path, name, age, pob, address):
        self.update_status(f"Capturing images for {name}...", "blue")
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        temp_profile_pic_path = os.path.join(dataset_path, "profile_temp.jpg")
        captured_first_image  = False

        while self.is_capturing and self.capture_count < self.target_capture_count:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame during dataset capture.")
                break

            # Apply CLAHE so captured training images are lighting-normalised
            frame = apply_clahe(frame)

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                face_img = frame[y:y+h, x:x+w]
                if face_img.size == 0:
                    continue

                img_path = os.path.join(dataset_path, f"{name}_{self.capture_count:03d}.jpg")
                cv2.imwrite(img_path, face_img)
                self.capture_count += 1
                self.update_status(
                    f"Captured {self.capture_count}/{self.target_capture_count} for {name}", "blue")

                if not captured_first_image:
                    cv2.imwrite(temp_profile_pic_path, face_img)
                    captured_first_image = True

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame,
                            f"Capturing: {self.capture_count}/{self.target_capture_count}",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

            # 0.5s sleep gives the person time to slightly shift pose between shots,
            # resulting in more varied and useful training images.
            time.sleep(0.5)

        self.is_capturing = False
        if self.cap:
            self.cap.release()
            self.cap = None

        if self.capture_count >= self.target_capture_count:
            profile_pic_db_path = temp_profile_pic_path if captured_first_image else DEFAULT_PROFILE_IMAGE
            if save_person_data(name, age, pob, address, profile_pic_db_path, self.user_id):
                messagebox.showinfo(
                    "Capture Complete",
                    f"Captured {self.capture_count} images for {name} and saved data.",
                    parent=self.window)
                log_recognition_event(name, None, "data_capture", self.user_id)
            else:
                messagebox.showerror("Database Error",
                                     f"Failed to save data for {name}.", parent=self.window)

            self.update_status(f"Capture for {name} done. Training model...", "blue")
            self.window.after(100, self._start_train_model_thread)
        else:
            self.update_status("Dataset capture stopped early.", "gray")

        self.window.after(0, self.stop_all_processes)

    # ------------------------------------------------------------------
    # Model training
    # ------------------------------------------------------------------

    def train_model(self):
        self.update_status("Training model... This may take a while.", "blue")
        try:
            representations, labels = [], []
            person_names = get_all_person_names()

            if not person_names:
                self.update_status("No person data to train model.", "orange")
                self.window.after(0, lambda: messagebox.showwarning("Training Aborted",
                                       "No person data found. Capture datasets first."))
                return

            for person_name in person_names:
                person_dir = os.path.join(DATA_DIR, person_name)
                if not os.path.isdir(person_dir):
                    continue
                for img_name in os.listdir(person_dir):
                    if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        continue
                    img_path = os.path.join(person_dir, img_name)
                    try:
                        embedding_objs = DeepFace.represent(
                            img_path,
                            model_name=EMBEDDING_MODEL,
                            detector_backend=DETECTOR_BACKEND,
                            enforce_detection=False
                        )
                        if embedding_objs:
                            representations.append(embedding_objs[0]["embedding"])
                            labels.append(person_name)
                    except Exception as e:
                        print(f"Could not get embedding for {img_path}: {e}")

            if not representations:
                self.update_status("No valid face images found for training.", "orange")
                self.window.after(0, lambda: messagebox.showwarning("Training Aborted",
                                       "No valid face images found for training."))
                return

            if len(set(labels)) < 2:
                self.window.after(0, lambda: messagebox.showerror("Training Error",
                                     "Training requires data for at least two different people.",
                                     parent=self.window))
                self.update_status("Training aborted: not enough data.", "red")
                return

            self.label_encoder  = LabelEncoder()
            labels_encoded      = self.label_encoder.fit_transform(labels)

            self.model = SVC(kernel='linear', probability=True)
            from sklearn.model_selection import train_test_split

            X_train, X_test, y_train, y_test = train_test_split(
                representations,
                labels_encoded,
                test_size=0.20,
                random_state=42,
                stratify=labels_encoded
            )

            self.model.fit(X_train, y_train)

            # Evaluate on held-out test set
            accuracy = self.model.score(X_test, y_test)
            print(f"Test accuracy: {accuracy:.2%}")
            self.update_status(f"Model trained. Test accuracy: {accuracy:.2%}", "green")
            self.model.fit(representations, labels_encoded)

            with open(MODEL_SAVE_PATH, 'wb') as f:
                pickle.dump(self.model, f)
            with open(LABEL_ENCODER_SAVE_PATH, 'wb') as f:
                pickle.dump(self.label_encoder, f)

            self.update_status("Model trained and saved successfully!", "green")
            self.window.after(0, lambda: messagebox.showinfo("Training Complete",
                                "Face recognition model trained and saved!"))
            self.recognize_button.config(state=tk.NORMAL)
            self.upload_button.config(state=tk.NORMAL)
            self.upload_video_button.config(state=tk.NORMAL)

        except Exception as e:
            self.update_status(f"Error during training: {e}", "red")
            messagebox.showerror("Training Error", f"Failed to train model: {e}")
            self.recognize_button.config(state=tk.DISABLED)
            self.upload_button.config(state=tk.DISABLED)
            self.upload_video_button.config(state=tk.DISABLED)
        finally:
            self.stop_all_processes()

    # ------------------------------------------------------------------
    # Real-time recognition
    # ------------------------------------------------------------------

    def start_realtime_recognition(self):
        if self.is_recognizing:
            messagebox.showwarning("Warning", "Real-time recognition already active.",
                                   parent=self.window)
            return
        if self.model is None or self.label_encoder is None:
            messagebox.showerror("Model Error",
                                 "No trained model found. Please train the model first.",
                                 parent=self.window)
            return

        self.is_recognizing = True
        self.is_capturing   = False
        self._disable_buttons_for_active_process()
        self.update_recognition_info()

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera.", parent=self.window)
            self.stop_all_processes()
            return

        self.recognition_thread = threading.Thread(
            target=self._realtime_recognition_thread, daemon=True)
        self.recognition_thread.start()
        self.update_status("Starting real-time recognition...", "blue")
        self._update_frame()

    def _realtime_recognition_thread(self):
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        while self.is_recognizing and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            # Apply CLAHE so captured training images are lighting-normalised
            frame = apply_clahe(frame)

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            recognized_this_frame = False

            for (x, y, w, h) in faces:
                face_img_bgr = frame[y:y+h, x:x+w]
                if face_img_bgr.size == 0:
                    continue

                try:
                    embedding_objs = DeepFace.represent(
                        face_img_bgr,
                        model_name=EMBEDDING_MODEL,
                        detector_backend=DETECTOR_BACKEND,
                        enforce_detection=False
                    )
                    if not embedding_objs:
                        raise ValueError("No embedding returned")

                    embedding     = np.array(embedding_objs[0]["embedding"]).reshape(1, -1)
                    probabilities = self.model.predict_proba(embedding)[0]
                    predicted_idx = np.argmax(probabilities)
                    confidence    = probabilities[predicted_idx]

                    if confidence >= CONFIDENCE_THRESHOLD:
                        predicted_name = self.label_encoder.inverse_transform([predicted_idx])[0]
                    else:
                        predicted_name = "Unknown"

                    timestamp      = time.strftime("%Y-%m-%d %H:%M:%S")
                    watchlisted    = is_on_watchlist(predicted_name)

                    with self.lock:
                        self.current_recognized_person = predicted_name
                        self.recognition_confidence    = confidence
                        self.recognition_timestamp     = timestamp
                        recognized_this_frame          = True

                        person_details   = get_person_data(predicted_name) if predicted_name != "Unknown" else None
                        details_string   = ""
                        profile_pic_path = DEFAULT_PROFILE_IMAGE

                        if person_details:
                            details_string = (
                                f"Age: {person_details.get('age', 'N/A')}\n"
                                f"Place of Birth: {person_details.get('place_of_birth', 'N/A')}\n"
                                f"Address: {person_details.get('address', 'N/A')}"
                            )
                            pic_filename = person_details.get('profile_pic_path')
                            if pic_filename:
                                profile_pic_path = os.path.join(
                                    DATA_DIR, predicted_name, pic_filename)
                            else:
                                profile_pic_path = DEFAULT_PROFILE_IMAGE
                        else:
                            details_string = "No additional details found."

                        self.window.after(
                            0, self.update_recognition_info,
                            predicted_name, confidence, timestamp,
                            details_string, profile_pic_path, watchlisted
                        )

                        # Only log and alert when the recognised person changes
                        if predicted_name != self.last_logged_person:
                            log_recognition_event(
                                predicted_name, confidence, "realtime", self.user_id)
                            self.last_logged_person = predicted_name

                            # Trigger SMS and alarm if person is on watchlist
                            if watchlisted:
                                self.window.after(
                                    0, self.update_status,
                                    f"⚠ ALERT: {predicted_name} is watchlisted!", "red"
                                )
                                trigger_alerts(predicted_name, confidence, "realtime")

                    color = (0, 0, 200) if watchlisted else (
                            (0, 255, 0) if predicted_name != "Unknown" else (0, 165, 255))
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    label = f"{'⚠ ' if watchlisted else ''}{predicted_name} ({confidence:.2f})"
                    cv2.putText(frame, label, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                except Exception as e:
                    print(f"Recognition error: {e}")
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(frame, "Error", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            if not recognized_this_frame:
                with self.lock:
                    if self.current_recognized_person != "None":
                        self.current_recognized_person = "None"
                        self.recognition_confidence    = 0.0
                        self.recognition_timestamp     = ""
                        self.window.after(0, self.update_recognition_info)

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

            time.sleep(0.01)

        self.stop_all_processes()

    # ------------------------------------------------------------------
    # Frame display
    # ------------------------------------------------------------------

    def _update_frame(self):
        if self.is_capturing or self.is_recognizing or self.is_processing_video:
            try:
                frame = self.frame_queue.get_nowait()

                label_w = self.video_label.winfo_width()  or 640
                label_h = self.video_label.winfo_height() or 480

                img        = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img_aspect = img.width / img.height
                lbl_aspect = label_w / label_h

                if img_aspect > lbl_aspect:
                    new_w, new_h = label_w, int(label_w / img_aspect)
                else:
                    new_w, new_h = int(label_h * img_aspect), label_h

                img    = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                imgtk  = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.config(image=imgtk, text="")

            except queue.Empty:
                pass

            self.window.after(10, self._update_frame)

    # ------------------------------------------------------------------
    # Uploaded image recognition
    # ------------------------------------------------------------------

    def upload_image_for_recognition(self):
        if self.is_capturing or self.is_recognizing or self.is_processing_video:
            messagebox.showwarning("Warning",
                                   "Please stop the current process first.",
                                   parent=self.window)
            return
        if self.model is None or self.label_encoder is None:
            messagebox.showerror("Model Error",
                                 "No trained model found. Please train the model first.",
                                 parent=self.window)
            return

        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.gif;*.bmp")]
        )
        if not file_path:
            return

        self.update_status(f"Processing: {os.path.basename(file_path)}...", "blue")
        self.update_recognition_info()

        try:
            img_bgr = cv2.imread(file_path)
            if img_bgr is None:
                messagebox.showerror("Error", "Could not load image.", parent=self.window)
                self.update_status("Image processing failed.", "red")
                return

            label_w = self.video_label.winfo_width()  or 640
            label_h = self.video_label.winfo_height() or 480
            h, w    = img_bgr.shape[:2]
            aspect  = w / h

            if aspect > label_w / label_h:
                new_w, new_h = label_w, int(label_w / aspect)
            else:
                new_w, new_h = int(label_h * aspect), label_h

            img_display = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            img_pil     = Image.fromarray(cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB))
            img_tk      = ImageTk.PhotoImage(image=img_pil)
            self.video_label.imgtk = img_tk
            self.video_label.config(image=img_tk, text="")

            embeddings = DeepFace.represent(
                img_bgr,
                model_name=EMBEDDING_MODEL,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False
            )

            if embeddings:
                embedding     = np.array(embeddings[0]["embedding"]).reshape(1, -1)
                probabilities = self.model.predict_proba(embedding)[0]
                predicted_idx = np.argmax(probabilities)
                confidence    = probabilities[predicted_idx]

                if confidence >= CONFIDENCE_THRESHOLD:
                    predicted_name = self.label_encoder.inverse_transform([predicted_idx])[0]
                else:
                    predicted_name = "Unknown"

                timestamp      = time.strftime("%Y-%m-%d %H:%M:%S")
                watchlisted    = is_on_watchlist(predicted_name)
                person_details = get_person_data(predicted_name) if predicted_name != "Unknown" else None
                details_string = ""
                profile_pic    = DEFAULT_PROFILE_IMAGE

                if person_details:
                    details_string = (
                        f"Age: {person_details.get('age', 'N/A')}\n"
                        f"Place of Birth: {person_details.get('place_of_birth', 'N/A')}\n"
                        f"Address: {person_details.get('address', 'N/A')}"
                    )
                    # Rebuild full path from stored basename
                    pic_filename = person_details.get('profile_pic_path')
                    if pic_filename:
                        profile_pic = os.path.join(
                            DATA_DIR, predicted_name, pic_filename)
                    else:
                        profile_pic = DEFAULT_PROFILE_IMAGE
                else:
                    details_string = "No additional details found."

                self.update_recognition_info(
                    predicted_name, confidence, timestamp,
                    details_string, profile_pic, watchlisted)

                status_msg = f"Identified: {predicted_name} (confidence: {confidence:.2f})"
                if watchlisted:
                    status_msg += " ⚠ WATCHLISTED"
                    trigger_alerts(predicted_name, confidence, "uploaded_image")

                self.update_status(status_msg, "red" if watchlisted else "green")
                log_recognition_event(predicted_name, confidence, "uploaded_image", self.user_id)

            else:
                self.update_recognition_info(
                    "No Face Detected", None,
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    "No faces found in the uploaded image.")
                self.update_status("No face detected in uploaded image.", "orange")
                log_recognition_event("No Face Detected", None, "uploaded_image", self.user_id)

        except Exception as e:
            messagebox.showerror("Recognition Error",
                                 f"An error occurred: {e}", parent=self.window)
            self.update_status("Error during image recognition.", "red")
            log_recognition_event("Error", None, "uploaded_image", self.user_id)

    # ------------------------------------------------------------------
    # Video upload recognition (NEW)
    # ------------------------------------------------------------------

    def upload_video_for_recognition(self):
        """
        Lets the user select a video file, then processes it frame by frame
        in a background thread. Every 5th frame is analysed to balance speed
        vs thoroughness. Results are shown in a summary popup when done.
        """
        if self.is_capturing or self.is_recognizing or self.is_processing_video:
            messagebox.showwarning("Warning",
                                   "Please stop the current process first.",
                                   parent=self.window)
            return
        if self.model is None or self.label_encoder is None:
            messagebox.showerror("Model Error",
                                 "No trained model found. Please train first.",
                                 parent=self.window)
            return

        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video Files", "*.mp4;*.avi;*.mov;*.mkv;*.wmv")]
        )
        if not file_path:
            return

        self.is_processing_video = True
        self._disable_buttons_for_active_process()
        self.update_status(f"Processing video: {os.path.basename(file_path)}...", "blue")

        self.video_thread = threading.Thread(
            target=self._process_video_thread,
            args=(file_path,),
            daemon=True
        )
        self.video_thread.start()
        self._update_frame()

    def _process_video_thread(self, file_path):
        """
        Background thread for video file recognition.

        Strategy:
        - Read every frame but only run DeepFace on every 5th frame.
          This is because consecutive video frames are nearly identical —
          processing all of them wastes time without improving accuracy.
        - Track how many frames each person appears in.
        - Log each new detection to the database.
        - Trigger watchlist alerts for flagged persons.
        - Show a summary popup when the video ends.
        """
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            self.window.after(0, messagebox.showerror,
                              "Video Error", "Could not open video file.")
            self.window.after(0, self.stop_all_processes)
            return

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        frame_count        = 0
        results            = {}   # {person_name: frame_count}
        alerted_persons    = set() # track who already got an alert this video
        total_frames       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps                = cap.get(cv2.CAP_PROP_FPS) or 25

        while self.is_processing_video:
            ret, frame = cap.read()
            if not ret:
                break  # End of video

            frame_count += 1

            # Show progress in status bar every 30 frames
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                self.window.after(
                    0, self.update_status,
                    f"Processing video... {progress:.0f}% ({frame_count}/{total_frames} frames)",
                    "blue"
                )

            # Only analyse every 5th frame — consecutive frames are nearly identical
            if frame_count % 5 != 0:
                try:
                    self.frame_queue.put_nowait(frame)
                except queue.Full:
                    pass
                continue

            # Apply CLAHE so captured training images are lighting-normalised
            frame = apply_clahe(frame)

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                face_img = frame[y:y+h, x:x+w]
                if face_img.size == 0:
                    continue

                try:
                    embedding_objs = DeepFace.represent(
                        face_img,
                        model_name=EMBEDDING_MODEL,
                        detector_backend=DETECTOR_BACKEND,
                        enforce_detection=False
                    )
                    if not embedding_objs:
                        continue

                    embedding     = np.array(embedding_objs[0]["embedding"]).reshape(1, -1)
                    probs         = self.model.predict_proba(embedding)[0]
                    idx           = np.argmax(probs)
                    confidence    = probs[idx]

                    if confidence >= CONFIDENCE_THRESHOLD:
                        name = self.label_encoder.inverse_transform([idx])[0]
                    else:
                        name = "Unknown"

                    results[name] = results.get(name, 0) + 1
                    log_recognition_event(name, confidence, "video_upload", self.user_id)

                    # Alert for watchlisted persons — but only once per video
                    if name not in alerted_persons and is_on_watchlist(name):
                        alerted_persons.add(name)
                        trigger_alerts(name, confidence, "video_upload")
                        self.window.after(
                            0, self.update_status,
                            f"⚠ ALERT: {name} detected in video!", "red"
                        )

                    # Draw annotation on frame
                    watchlisted = name in alerted_persons
                    color = (0, 0, 200) if watchlisted else (
                            (0, 255, 0) if name != "Unknown" else (0, 165, 255))
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, f"{name} ({confidence:.2f})",
                                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                    # Reconstruct the full profile picture path for display
                    video_person_details = get_person_data(name) if name != "Unknown" else None
                    if video_person_details:
                        vid_pic_filename = video_person_details.get('profile_pic_path')
                        vid_profile_pic = os.path.join(DATA_DIR, name, vid_pic_filename) \
                            if vid_pic_filename else DEFAULT_PROFILE_IMAGE
                    else:
                        vid_profile_pic = DEFAULT_PROFILE_IMAGE

                    # Show current frame with annotation
                    self.window.after(0, self.update_recognition_info,
                                      name, confidence,
                                      time.strftime("%Y-%m-%d %H:%M:%S"),
                                      f"Detected in video frame {frame_count}",
                                      vid_profile_pic, watchlisted)

                except Exception as e:
                    print(f"Video frame {frame_count} error: {e}")

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

        cap.release()
        self.is_processing_video = False

        # Build summary — exclude Unknown from the main list
        known_results = {k: v for k, v in results.items() if k != "Unknown"}
        unknown_count = results.get("Unknown", 0)

        if known_results:
            summary_lines = [
                f"{name}: detected in {count} frame(s)"
                + (" ⚠ WATCHLISTED" if name in alerted_persons else "")
                for name, count in sorted(known_results.items(),
                                          key=lambda x: x[1], reverse=True)
            ]
            if unknown_count:
                summary_lines.append(f"Unknown faces: {unknown_count} frame(s)")
            summary = "\n".join(summary_lines)
        else:
            summary = f"No known faces detected.\nUnknown faces: {unknown_count} frame(s)"

        self.window.after(0, messagebox.showinfo,
                          "Video Processing Complete",
                          f"Results from {os.path.basename(file_path)}:\n\n{summary}")
        self.window.after(0, self.update_status, "Video processing complete.", "green")
        self.window.after(0, self.stop_all_processes)

    # ------------------------------------------------------------------
    # Button state helpers
    # ------------------------------------------------------------------

    def _disable_buttons_for_active_process(self):
        """Disables all action buttons and enables Stop when a process starts."""
        self.stop_button.config(state=tk.NORMAL)
        self.capture_button.config(state=tk.DISABLED)
        self.recognize_button.config(state=tk.DISABLED)
        self.upload_button.config(state=tk.DISABLED)
        self.upload_video_button.config(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Stop / shutdown
    # ------------------------------------------------------------------

    def stop_all_processes(self):
        self.is_capturing        = False
        self.is_recognizing      = False
        self.is_processing_video = False
        self.last_logged_person  = None

        self.update_status("Stopping all processes...", "orange")

        if self.dataset_thread and self.dataset_thread.is_alive():
            self.dataset_thread.join(timeout=1.0)

        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None

        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

        self.stop_button.config(state=tk.DISABLED)
        self.upload_button.config(state=tk.NORMAL)
        self.upload_video_button.config(state=tk.NORMAL)

        if self.model and self.label_encoder:
            self.recognize_button.config(state=tk.NORMAL)
        else:
            self.recognize_button.config(state=tk.DISABLED)

        if self.user_role in ('admin', 'data_entry'):
            self.capture_button.config(state=tk.NORMAL)
        else:
            self.capture_button.config(state=tk.DISABLED)

        self.video_label.config(image="", text="Live Camera / Video Feed")
        self.update_status("All processes stopped.", "green")

    def on_closing(self):
        if messagebox.askokcancel("Quit", "Do you want to quit?", parent=self.window):
            self.stop_all_processes()
            self.window.destroy()

    # ------------------------------------------------------------------
    # Admin / Watchlist / Logs / About
    # ------------------------------------------------------------------

    def open_admin_panel(self):
        if self.user_role != 'admin':
            messagebox.showwarning("Permission Denied",
                                   "You do not have permission to access the Admin panel.",
                                   parent=self.window)
            return
        AdminPanel(self.window)

    def open_watchlist_panel(self):
        if self.user_role != 'admin':
            messagebox.showwarning("Permission Denied",
                                   "You do not have permission to manage the watchlist.",
                                   parent=self.window)
            return
        WatchlistPanel(self.window, self.user_id)

    def show_recognition_logs(self):
        LogsViewer(self.window)

    def show_about_dialog(self):
        messagebox.showinfo(
            "About Black_At_Face_Systems",
            "Black_At_Face_Systems v2.0\n\n"
            "A facial recognition application built with Tkinter, OpenCV, and DeepFace.\n"
            "Developed by [Onyango:Acola / Black_At_Tech]\n\n"
            "This software is intended for educational and demonstration purposes ONLY."
        )


# ---------------------------------------------------------------------------
# AdminPanel
# ---------------------------------------------------------------------------

class AdminPanel:
    def __init__(self, parent_window):
        self.root = tk.Toplevel(parent_window)
        self.root.title("Admin Panel - User Management")
        self.root.geometry("600x400")
        self.root.grab_set()
        self.root.transient(parent_window)
        self.root.configure(bg=BACKGROUND_COLOR)

        tk.Label(self.root, text="User Management",
                 font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                 bg=BACKGROUND_COLOR, fg=PRIMARY_COLOR).pack(pady=10)

        tree_frame = tk.Frame(self.root, bg=BACKGROUND_COLOR)
        tree_frame.pack(pady=5, fill="both", expand=True, padx=10)

        self.user_tree = ttk.Treeview(
            tree_frame, columns=("ID", "Username", "Role"), show="headings")
        self.user_tree.heading("ID",       text="ID")
        self.user_tree.heading("Username", text="Username")
        self.user_tree.heading("Role",     text="Role")
        self.user_tree.column("ID",       width=50,  stretch=tk.NO)
        self.user_tree.column("Username", width=200, stretch=tk.YES)
        self.user_tree.column("Role",     width=100, stretch=tk.NO)
        self.user_tree.pack(side=tk.LEFT, fill="both", expand=True)

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical",
                                  command=self.user_tree.yview)
        self.user_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill="y")

        btn_frame = tk.Frame(self.root, bg=BACKGROUND_COLOR)
        btn_frame.pack(pady=10)

        for label, cmd, color in [
            ("→ User",      lambda: self.change_role('user'),       ACCENT_COLOR),
            ("→ Data Entry", lambda: self.change_role('data_entry'), ACCENT_COLOR),
            ("→ Admin",     lambda: self.change_role('admin'),      ACCENT_COLOR),
            ("Delete User", self.delete_selected_user,              DANGER_COLOR),
            ("Refresh",     self.load_users,                        PRIMARY_COLOR),
        ]:
            tk.Button(btn_frame, text=label, command=cmd,
                      font=(FONT_FAMILY, BODY_FONT_SIZE),
                      bg=color, fg=TEXT_COLOR).pack(side=tk.LEFT, padx=5)

        self.load_users()

    def load_users(self):
        for item in self.user_tree.get_children():
            self.user_tree.delete(item)
        for user in get_all_users():
            self.user_tree.insert("", "end",
                                  values=(user["id"], user["username"], user["role"]))

    def change_role(self, new_role):
        selected = self.user_tree.selection()
        if not selected:
            messagebox.showwarning("Selection Error", "Please select a user.", parent=self.root)
            return
        user_id  = self.user_tree.item(selected)["values"][0]
        username = self.user_tree.item(selected)["values"][1]

        if messagebox.askyesno("Confirm",
                               f"Change '{username}' role to '{new_role}'?", parent=self.root):
            if update_user_role(user_id, new_role):
                messagebox.showinfo("Success",
                                    f"'{username}' is now '{new_role}'.", parent=self.root)
                self.load_users()
            else:
                messagebox.showerror("Error", "Failed to update role.", parent=self.root)

    def delete_selected_user(self):
        selected = self.user_tree.selection()
        if not selected:
            messagebox.showwarning("Selection Error", "Please select a user.", parent=self.root)
            return
        user_id  = self.user_tree.item(selected)["values"][0]
        username = self.user_tree.item(selected)["values"][1]

        if username == "admin":
            messagebox.showwarning("Security Warning",
                                   "The default 'admin' account cannot be deleted.",
                                   parent=self.root)
            return

        if messagebox.askyesno("Confirm Deletion",
                               f"Delete user '{username}'?", parent=self.root):
            if delete_user(user_id):
                messagebox.showinfo("Success",
                                    f"User '{username}' deleted.", parent=self.root)
                self.load_users()
            else:
                messagebox.showerror("Error", "Failed to delete user.", parent=self.root)


# ---------------------------------------------------------------------------
# WatchlistPanel
# ---------------------------------------------------------------------------

class WatchlistPanel:
    """
    Admin-only panel for managing the watchlist.
    Admins can add persons to the watchlist (with a reason) and remove them.
    Persons on the watchlist trigger SMS and alarm alerts when recognised.
    """

    def __init__(self, parent_window, current_user_id):
        self.current_user_id = current_user_id

        self.root = tk.Toplevel(parent_window)
        self.root.title("Admin Panel - Watchlist Management")
        self.root.geometry("750x500")
        self.root.grab_set()
        self.root.transient(parent_window)
        self.root.configure(bg=BACKGROUND_COLOR)

        tk.Label(self.root,
                 text="Watchlist Management",
                 font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                 bg=BACKGROUND_COLOR, fg=WATCHLIST_COLOR).pack(pady=10)

        tk.Label(self.root,
                 text="Persons on this list will trigger SMS and alarm alerts when recognised.",
                 font=(FONT_FAMILY, BODY_FONT_SIZE),
                 bg=BACKGROUND_COLOR, fg="#555555").pack()

        # --- Watchlist table ---
        tree_frame = tk.Frame(self.root, bg=BACKGROUND_COLOR)
        tree_frame.pack(pady=5, fill="both", expand=True, padx=10)

        cols = ("Person Name", "Reason", "Added By", "Added At")
        self.watch_tree = ttk.Treeview(tree_frame, columns=cols, show="headings")
        for col in cols:
            self.watch_tree.heading(col, text=col)
        self.watch_tree.column("Person Name", width=150, stretch=tk.NO)
        self.watch_tree.column("Reason",      width=220, stretch=tk.YES)
        self.watch_tree.column("Added By",    width=100, stretch=tk.NO)
        self.watch_tree.column("Added At",    width=150, stretch=tk.NO)
        self.watch_tree.pack(side=tk.LEFT, fill="both", expand=True)

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical",
                                  command=self.watch_tree.yview)
        self.watch_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill="y")

        # --- Add to watchlist form ---
        add_frame = tk.LabelFrame(self.root, text="Add Person to Watchlist",
                                  font=(FONT_FAMILY, BODY_FONT_SIZE, "bold"),
                                  bg=BACKGROUND_COLOR, fg=WATCHLIST_COLOR,
                                  padx=10, pady=5)
        add_frame.pack(fill="x", padx=10, pady=5)

        # Person name dropdown — only shows persons already in the database
        tk.Label(add_frame, text="Person:", font=(FONT_FAMILY, BODY_FONT_SIZE),
                 bg=BACKGROUND_COLOR, fg=LABEL_TEXT_COLOR).grid(
            row=0, column=0, sticky="w", padx=5)
        self.person_var = tk.StringVar()
        person_names    = get_all_person_names()
        if not person_names:
            person_names = ["No persons in database"]
        self.person_dropdown = ttk.Combobox(
            add_frame, textvariable=self.person_var,
            values=person_names, state="readonly", width=25)
        self.person_dropdown.grid(row=0, column=1, padx=5, pady=3, sticky="ew")

        tk.Label(add_frame, text="Reason:", font=(FONT_FAMILY, BODY_FONT_SIZE),
                 bg=BACKGROUND_COLOR, fg=LABEL_TEXT_COLOR).grid(
            row=1, column=0, sticky="w", padx=5)
        self.reason_entry = tk.Entry(add_frame, width=40, bd=2,
                                     font=(FONT_FAMILY, BODY_FONT_SIZE),
                                     relief=tk.FLAT, bg="#e0e0e0")
        self.reason_entry.grid(row=1, column=1, padx=5, pady=3, sticky="ew")

        add_frame.grid_columnconfigure(1, weight=1)

        # --- Action buttons ---
        btn_frame = tk.Frame(self.root, bg=BACKGROUND_COLOR)
        btn_frame.pack(pady=8)

        for label, cmd, color in [
            ("Add to Watchlist",      self._add_to_watchlist,      WATCHLIST_COLOR),
            ("Remove from Watchlist", self._remove_from_watchlist, DANGER_COLOR),
            ("Refresh",               self.load_watchlist,         PRIMARY_COLOR),
        ]:
            tk.Button(btn_frame, text=label, command=cmd,
                      font=(FONT_FAMILY, BODY_FONT_SIZE),
                      bg=color, fg=TEXT_COLOR).pack(side=tk.LEFT, padx=5)

        self.load_watchlist()

    def load_watchlist(self):
        for item in self.watch_tree.get_children():
            self.watch_tree.delete(item)
        for entry in get_watchlist():
            self.watch_tree.insert("", "end", values=(
                entry["person_name"],
                entry["reason"]       or "No reason given",
                entry["added_by_username"] or "N/A",
                entry["added_at"]
            ))

    def _add_to_watchlist(self):
        person_name = self.person_var.get().strip()
        reason      = self.reason_entry.get().strip()

        if not person_name or person_name == "No persons in database":
            messagebox.showerror("Input Error",
                                 "Please select a person from the dropdown.",
                                 parent=self.root)
            return
        if not reason:
            messagebox.showerror("Input Error",
                                 "Please enter a reason for watchlisting.",
                                 parent=self.root)
            return

        if add_to_watchlist(person_name, reason, self.current_user_id):
            messagebox.showinfo("Success",
                                f"'{person_name}' added to watchlist.", parent=self.root)
            self.reason_entry.delete(0, tk.END)
            self.load_watchlist()
        else:
            messagebox.showwarning("Already Watchlisted",
                                   f"'{person_name}' is already on the watchlist.",
                                   parent=self.root)

    def _remove_from_watchlist(self):
        selected = self.watch_tree.selection()
        if not selected:
            messagebox.showwarning("Selection Error",
                                   "Please select a person to remove.",
                                   parent=self.root)
            return

        person_name = self.watch_tree.item(selected)["values"][0]

        if messagebox.askyesno("Confirm Removal",
                               f"Remove '{person_name}' from the watchlist?",
                               parent=self.root):
            if remove_from_watchlist(person_name):
                messagebox.showinfo("Success",
                                    f"'{person_name}' removed from watchlist.",
                                    parent=self.root)
                self.load_watchlist()
            else:
                messagebox.showerror("Error", "Failed to remove from watchlist.",
                                     parent=self.root)


# ---------------------------------------------------------------------------
# LogsViewer
# ---------------------------------------------------------------------------

class LogsViewer:
    def __init__(self, parent_window):
        self.root = tk.Toplevel(parent_window)
        self.root.title("Recognition Logs")
        self.root.geometry("850x500")
        self.root.grab_set()
        self.root.transient(parent_window)
        self.root.configure(bg=BACKGROUND_COLOR)

        tk.Label(self.root, text="System Recognition Logs",
                 font=(FONT_FAMILY, HEADER_FONT_SIZE, "bold"),
                 bg=BACKGROUND_COLOR, fg=PRIMARY_COLOR).pack(pady=10)

        tree_frame = tk.Frame(self.root, bg=FRAME_BG_COLOR, bd=2, relief=tk.GROOVE)
        tree_frame.pack(padx=10, pady=5, fill="both", expand=True)

        cols = ("Timestamp", "Event Type", "User", "Person Name", "Details")
        self.log_tree = ttk.Treeview(tree_frame, columns=cols, show="headings")
        for col in cols:
            self.log_tree.heading(col, text=col)
        self.log_tree.column("Timestamp",   width=150, stretch=tk.NO)
        self.log_tree.column("Event Type",  width=110, stretch=tk.NO)
        self.log_tree.column("User",        width=110, stretch=tk.NO)
        self.log_tree.column("Person Name", width=140, stretch=tk.NO)
        self.log_tree.column("Details",     width=300, stretch=tk.YES)
        self.log_tree.pack(side=tk.LEFT, fill="both", expand=True)

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical",
                                  command=self.log_tree.yview)
        self.log_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill="y")

        tk.Button(self.root, text="Refresh Logs", command=self.load_logs,
                  font=(FONT_FAMILY, BODY_FONT_SIZE),
                  bg=PRIMARY_COLOR, fg=TEXT_COLOR).pack(pady=5)

        self.load_logs()

    def load_logs(self):
        for item in self.log_tree.get_children():
            self.log_tree.delete(item)
        for log in get_recognition_logs():
            self.log_tree.insert("", "end", values=(
                log["timestamp"], log["event_type"], log["username"],
                log["person_name"], log["details"]
            ))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()

    root = tk.Tk()
    root.withdraw()

    app_instance = None

    def start_main_app(user_info):
        global app_instance
        root.deiconify()
        app_instance = FaceRecognitionApp(root, user_info)

    LoginWindow(root, start_main_app)
    root.mainloop()
