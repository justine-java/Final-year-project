# Introduction

## System overview

Black_At_Face_Systems is a Desktop facial recognition security application built using Python. It is designed to assist law enforcement and security personnel in identifying persons of interest from live camera feeds, uploaded images and uploaded video files. When a watchlisted person is recognized, the system immediately triggers an SMS alert to the designated officer and plays and an audio alarm.

The system was developed as a prototype for integration with CCTV monitoring infrastructure at North Kyoga Police, with the intention of reducing manual effort required to monitor multiple camera feeds simultaneously.

## Purpose of this document

This document serves as a completed technical and user reference for Black_At_Face_Systems version 1.0. It covers:

- System architecture and component descriptions
- Installation and environment setup
- Database design and schema
- User roles and access control
- Feature descriptions and operating procedures
- Configuration reference
- Code structure and module documentation
- Known limitations and future work

## Target Audience

This document is intended for:

- System administrators responsible for installation and configuration
- Security operators who will use the system daily
- Developers who may extend or maintain the codebase
- Academic supervisors reviewing the project implementation

## Technology stack

| Component         | Technology          | Purpose                                          |
| ----------------- | ------------------- | ------------------------------------------------ |
| GUI Framework     | Tkinter (Python)    | Desktop user interface                           |
| Computer Vision   | OpenCV (cv2)        | Camera capture, face detection, frame processing |
| Face Recognition  | DeepFace + VGG-Face | Embedding extraction from face images            |
| Classifier        | sckit-learn SVM     | Person identity prediction from embeddings       |
| Database          | SQLite3             | User records, person data, logs, watchlist       |
| Password Security | bycrypt             | Secure password hashing and verification         |
| SMS alerts        | Twilio API          | Real-time SMS notification to officers           |
| Audio alarm       | pygame.mixer        | Audible alarm on watchlist detection             |
| Image processing  | Pillow (PIL)        | Image conversion and display in Tkinter          |

# System architecture

## High-level architecture

The system follows a layered architecture with clear separation between user interface layer, the application logic layer, and data layer. Two python files form the entire system:

- Main.py: All GUI components, camera handling, recognition logic, threading, and alert triggering
- Database.py: All SQLite operations, password utilities, watchlist management, SMS alerts and alarm playback

The two files communicate through direct function imports. Main.py imports 15 specific functions from database.py, keeping tasks clearly separated.

## Threading model

The application uses multiple concurrent threads to keep the user interface responsive during long running operations:

| Thread             | Type               | Task                                              |
| ------------------ | ------------------ | ------------------------------------------------- |
| Main thread        | Tkinter event loop | UI updates, button events, window redraws         |
| Database thread    | Daemon             | Camera capture, face cropping, image saving       |
| Recognition thread | Daemon             | Continuous face detection and SVM prediction      |
| Training thread    | Daemon             | DeepFace embedding extraction and SVM fitting     |
| Video thread       | Daemon             | Frame-by-frame processing of uploaded video files |
| SMS thread         | Daemon             | Twilio API call for each SMS alert (non-blocking) |
| Alarm thread       | Daemon             | pygame audio playback for alarm sound             |

Thread safety is maintained through threading.Lock() which prevents the recognition thread and the main thread from simultaneously accessing shared recognition state variables.

Frane communication between the recognition/capture thread and the display loop uses queue.Queue(maxsize=1). This ensures the display always shows the most frame rather than queuing stale frames, preventing visual lag.

## Data flow- recognition

The recognition data flow proceeds through the following stages:

- Camera frame is captured by OpenCV VideoCapture
- Haar cascade detector finds face bounding boxes in the grayscale frame
- Each detected face region is cropped from the frame
- DeepFace.represent() extracts a 2622-dimensional VGG-Face embedding vector
- The SVM classifier predicts the person identity from the embedding
- Predict_proba() returns confidence scores for all known persons
- If confidence is below CONFIDENCE_THRESHOLD (0.50), person is labelled unknown
- The result is checked against the watchlist database
- Recognition panel is updated via window.after() on the main thread
- If watchlisted and person changed since last log: SMS and the alarm alerts fire in daemon threads

# Installation and setup

## System requirements

| Requirement      | Specification                                                            |
| ---------------- | ------------------------------------------------------------------------ |
| Operating system | Windows 10                                                               |
| Python version   | Python 3.10.9                                                            |
| RAM              | Minimum 4GB recommended (DeepFace loads large model weights)             |
| Storage          | At least 2GB free (model weights and dataset images)                     |
| Camera           | USB webcam or built-in camera (index 0)                                  |
| Internet         | Required for first run (DeepFace downloads model weights) and SMS alerts |

## Python package installation

Run the following in your terminal or command prompt to install all required packages:

pip install deepface opencv-python pillow scikit-learn bcrypt twilio pygame

## Project folder structure

After installation, your project folder should contain the following files and directories:

Black_At_Face_Systems/

main.py # Main application

database.py # Database and alert module

app_data.db # SQLite dataset (auto created on first run)

face_recognition_model.pkl # Trained SVM model (created after training)

label_encoder.pkl # label encoder (created after training)

default_profile.png # Placeholder profile image (auto created)

logo.png # Application logo (auto created if missing)

alarm.wav # Alarm sound file (you must provide this)

data/ # Face image dataset folder

PersonName1/ # One folder per captured person

PersonName1_000.jpg

PersonName1_002.jpg

PersonName2/

…………..

## Environment variables

Before running the application, set the following variables. These keep sensitive credentials out of your source code

set ADMIN_PASSWORD=YourSecureAdminpass1!

set TWILIO_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxx

set TWILIO_TOKEN=your_auth_token_here

set TWILIO_FROM=+1235687638932

set ALERT_TO=+2567000000

set ALARM_SOUND=alarm.wav

set ALERT_COOLDOWN=60

| Variable       | Required    | Description                                                                 |
| -------------- | ----------- | --------------------------------------------------------------------------- |
| ADMIN_PASSWORD | Recommended | Password for the default admin account. Defaults to changeme123! If not set |
| TWILIO_SID     | For SMS     | Your Twilio account SID from the Twilio console dashboard                   |
| TWILIO_TOKEN   | For SMS     | Your Twilio auth token. Treat as a password- never share                    |
| TWILIO_FROM    | For SMS     | Your Twilio phone number in international format e.g. +1234567890           |
| ALERT_TO       | For SMS     | Destination phone number for alerts e.g. +256778287585                      |
| ALARM_SOUND    | Optional    | Path to alarm WAV file. Defaults to larm.wav in the project folder          |
| ALERT_COOLDOWN | Optional    | Seconds between repeated alerts for the same person. Default is 60          |
| DB_PATH        | Optional    | Custom path for the SQLite database file. Defaults to app_data.db           |

## Running the application

Navigate to the project folder and run:

python main.py

On first launch, the system automatically:

- Creates default_profile.png and logo.png placeholder images if missing
- Creates the SQLite database app_data.db
- Creates all five database tables
- Creates a default admin account using ADMIN_PASSWORD

The login window appears immediately. Log in with username admin and the password you set in ADMIN_PASSWORD.

# Database design

## Overview

The system uses a single SQLite database file (app_data.db) containing 5 tables. SQLite was chosen because it requires no separate server installation, stores everything in a single portable file, and is fully sufficient for a single-operator desktop application.

## Table: users

Stores all system user account including their role and hashed password.

| Column        | Type    | Constraint          | Description                                     |
| ------------- | ------- | ------------------- | ----------------------------------------------- |
| id            | INTEGER | PK, AUTOINCREMENT   | Unique identifier, auto-assigned                |
| username      | TEXT    | UNIQUE, NOT NULL    | Login username, must be unique across all users |
| password_hash | TEXT    | NOT NULL            | bycrpyt hash of the password, never plain text  |
| Role          | TEXT    | CHECK, DEFAULT user | One of: admin, user, data_entry                 |

## Table: persons

Stores personal details of individuals whose faces have been captured and enrolled in the system.

| Column           | Type    | Constraint            | Description                                   |
| ---------------- | ------- | --------------------- | --------------------------------------------- |
| id               | INTEGER | PK, AUTOINCREMENT     | Unique identifier                             |
| name             | TEXT    | UNIQUE, NOT NULL      | Full name, used as the recognition identifier |
| age              | INTEGER | NULL allowed          | Age in years, optional                        |
| place_of_birth   | TEXT    | NULL allowed          | Place of birth, optional                      |
| address          | TEXT    | NULL allowed          | Current address, optional                     |
| profile_pic_path | TEXT    | NULL allowed          | Filename of the profile photo (basename only) |
| add_by_user_id   | INTEGER | FK to users, SET NULL | ID of the user who captured this person       |

## Table: recognition_logs

Records every face recognition event- live, image or video upload for audit and reporting purposes.

| Column            | Type     | Constraint                | Description                                               |
| ----------------- | -------- | ------------------------- | --------------------------------------------------------- |
| id                | INTEGER  | PK, AUTOINCREMENT         | Unique log entry identifier                               |
| timestamp         | DATETIME | DEFAULT CURRENT_TIMESTAMP | Auto-set to database server time at insert                |
| recognized_person | TEXT     | NULL allowed              | Name matched, Unknown, or No Face detected                |
| confidence        | REAL     | NULL allowed              | SVM confidence score between 0.0 and 1.0                  |
| log-type          | TEXT     | NOT NULL                  | realtime, uploaded_image, uploaded_video, or data_capture |
| user_id           | INTEGER  | FK to users, SET NULL     | ID of the logged-in user who triggered the event          |

## Table: watchlist

Contains persons flagged by administrators. When a watchlisted person is recognized, SMS and alarm, alerts are triggered immediately.

| Column      | Type     | Constraint                | Description                                           |
| ----------- | -------- | ------------------------- | ----------------------------------------------------- |
| id          | INTEGER  | PK, AUTOINCREMENT         | Unique identifier                                     |
| person_name | TEXT     | UNIQUE, NOT NULL          | Must match name in persons table exactly              |
| reason      | TEXT     | NULL allowed              | Why this person is flagged, and included in SMS alert |
| added_by    | INTEGER  | FK to users, SET NULL     | Admin user who added the watchlist entry              |
| added_at    | DATETIME | DEFAULT CURRENT_TIMESTAMP | Timestamp when the entry was created                  |

## Table: alert_log

Tracks every SMS and alarm alert sent. Used to enforce the cooldown period and prevent alert flooding when a person is continuously visible.

| Column      | Type     | Constraint                | Description                               |
| ----------- | -------- | ------------------------- | ----------------------------------------- |
| id          | INTEGER  | PK, AUTOINCREMENT         | Unique identifier                         |
| person_name | TEXT     | NOT NULL                  | Name of the person the alert was sent for |
| alert_type  | INTEGER  | NOT NULL                  | Either SMS or alarm                       |
| sent_at     | DATETIME | DEFAULT CURRENT_TIMESTAMP | Auto-set when the alert was recorded      |

## Database indexes

Three indexes are created to speed up the most frequently executed queries.

| Index Name           | Table/Columns                       | Tasks                                                                      |
| -------------------- | ----------------------------------- | -------------------------------------------------------------------------- |
| idx_logs_timestamp   | recognition_logs(timestamp)         | Speeds up the logs viewer which sorts newest first                         |
| idx_logs_person      | recognition_logs(recognized_person) | Speeds up filtering logs by person name                                    |
| idx_alert_log_person | alert_log(person_name, sent_at)     | Composite index for the cooldown check query which filters on both columns |

# User roles and access control

## Role overview

Black_At_Face_Systems implements Role-Based Access Control (RBAC) with three user roles. Access is enforced at two levels:

The UI level- buttons are disabled for unauthorized roles

The method level- each restricted function checks the role before proceeding, preventing bypass through code.

| Role       | Permissions                                                                                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| admin      | Full access to all features: capture dataset, start recognition, upload images and videos, manage users & watchlist, view logs.<br><br>Cannot be deleted from the system. |
| data_entry | Can capture datasets to enroll new persons.<br><br>Can start recognition, upload images and videos.<br><br>Cannot access Admin menu, manage users or manage watchlist.    |
| user       | Read-only recognition role. Can start recognition, upload images and videos.<br><br>Cannot capture dataset, manage users, or manage watchlist                             |

## Default admin account

A default admin account is created automatically on first launch with username admin. The password is read from the ADMIN_PASSWORD environment variable.

If that variable is not set, the fallback password is changeme123! Which must be changed immediately before deployment.

The default admin account cannot be deleted through the Admin Panel. This protects against accidentally locking out the only admin.

## Password policy

All passwords must meet the following requirements enforced at registration:

- Minimum 8 characters in length
- At least one uppercase letter (A-Z)
- At least one lowercase letter (a-z)
- At least one digit (0-9)

Passwords are stored as bcrypt hashes; the plain text password is never written to disk or the database. Even if the database file is stolen, passwords cannot be recovered from the stored hashes without brute force which bycrypt makes computationally expensive.

## Self-registration

New users can register themselves through the Register New User link on the login screen. Self-registered users may only choose the user or data_entry role. The admin role can only be assigned by an existing admin through the Admin Panel after account is created.

# Feature reference

## Dataset capture

Dataset capture enrolls a new person into the system by capturing 200 face images from the live camera feed and saving their personal details to the database.

Who can use it

Users with the admin or data_entry role.

How to use it

- Fill the personal Information form; Full name (required), Age, Place of Birth, and Adress
- Click the green Capture Dataset button
- If the person already exists, confirm whether to add more images
- Position the person's face in front of the camera
- Instruct the person to slowly vary their head angle during capture
- The system captures 200 images over approximately 100 seconds (0.5s between shots)
- After the capture completes, personal data is saved and model training starts automatically

Important notes

- The status bar shows capture progress in real-time
- A blue rectangle is drawn around the detected face on the camera feed
- The first captured face image is saved as the person's profile picture
- If Stop All is clicked before 200 images are captured, the session ends without saving or training

## Model training

After dataset capture completes, the system automatically trains an SVM (Support Vector Machine) classifier using the captured face images. Training runs in a background thread so the window remains responsive throughout.

Training process

DeepFace.represent() extracts a 2622-dimensional VGG-Face embedding for every captured image

LabelEnconder converts person names to numeric class labels

SVC (linear kernel, probability=True) learns the classification boundaries

The trained model and encoder are saved to face_recongnition_model.pkl and label_encoder.pkl

Important notes

- Training requires at least 2 different persons in the database
- Training time increases with number of persons and images- expect 5-15 minutes for large datasets
- The status bar shows which person is currently being processed
- Training can be manually triggered from File > Load Model if the model files are already present

## Real-Time recognition

Starts continuous face recognition from the live camera feed. Each detected face is identified and the result is displayed in the recognition panel

Who can use it

All roles. Requires a trained model to be loaded.

Rectangle colors on camera feed

| Color  | Meaning                                                 |
| ------ | ------------------------------------------------------- |
| Green  | Known person recognized with confidence above threshold |
| Orange | Face detected but confidence too low- labelled unknown  |
| Blue   | Watchlisted person detected-alerts are firing           |
| Red    | Recognition processing error on this face               |

Alert behavior

When a watchlisted person is first recognized, the system immediately fires an SMS alert and plays the alarm. Subsequent detections of the same person within the cooldown period (default 60 seconds) are suppressed to prevent flooding. A new alert fires if the person leaves the frame and returns after the cooldown expires.

## Image upload recognition

Allows recognition from a static image file selected from disk. The image is displayed in the camera feed panel and the recognition result is shown in the recognition panel. If the recognized person is watchlisted, alerts fire immediately.

Support formats

png, jpg, jpeg, gif, bmp

## Video upload recognition

Processes a video file frame by frame. To balance speed and thoroughness, DeepFace analysis runs on every 5<sup>th</sup> frame- consecutive frames are nearly identical so analyzing all of them wastes time without improving accuracy.

Supported formats

mp4, avi, mov, mkv, wmv

Output

After video finishes, a summary popup shows every recognized person and the number of frames they appeared in.

Watchlisted persons are marked with warning symbol. Each unique person only triggers one alert per video session regardless of how many frames they appear in.

## Watchlist management

Accessible via Admin > Manage Watchlist. Allows administrators to flag specific persons so they trigger alerts when recognized.

Who can use it

Admin role only

How to add a person

- Open Admin > Manage Watchlist
- Select the person from the dropdown (only persons already in the database appear)
- Enter the reason e.g. Murder suspect
- Click Add to Watchlist

## User management

Accessible via Admin > Manage Users. Allows administrators to view all systems users, changes their roles and delete accounts.

Who can use it

Admin role only

Available actions

Change user's role to user, data_entry or admin

Delete a user account (the default admin account is protected from deletion)

Refresh the user list

## Recognition logs

Accessible via Admin > View Recognition Logs. Displays a complete history of all recognition events in reverse chronological order, including who was recognized, what the confidence score was, what type of event it was, and which operator triggered it.

# SMS Alert System

## How it works

When a watchlisted person is recognized, the system calls trigger_alerts() from database.py. this function verifies if the person is on watchlist, checks the cooldown period, then launches two daemon threads;

The SMS via Twilio and the alarm sound via pygame.

Both run in the background without pausing the recognition loop.

## SMS message format

The officer receives the following message on their phone:

SECURITY ALERT - Black_At_Face_Systems

Person: Justine Onyango

Reason: Murder suspect

Confidence: 87%

Source: realtime

Time: 2026-05-18 14:35:22

## Alert cooldown

To prevent flooding the officer's phone, each person has an independent SMS cooldown and alarm cooldown in the alert_log table. The default cooldown is 60 seconds, which can be configured via ALERT_COOLDOWN environment variable. The cooldown is checked before every alert using the composite database index for the maximum speed.

## Setting up Twilio

Create a free account at [www.twilio.com](http://www.twilio.com)

Verify your phone number on the Twilio dashboard

Purchase a Twilio phone number (from the phone Numbers section)

Copy your Account SID and auth Token from the dashboard

Set the four environment variables: TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, ALERT_TO

Phone numbers must be in international format: +256778287585 not 0778287585

On the free trial, SMS can only be sent to verified numbers. After upgrading, alerts can be sent to any number including MTN Uganda and Airtel Uganda Numbers.

## If SMS is not configured

The application runs fully without Twilio credentials. If any credential is missing, send_sms_alert() prints a warning to the terminal and returns without crashing. All other features including live recognition, image and video upload and audio work normally.

# Code module reference

## database.py - Public Functions

| Function                                                 | Description                                                                                                  |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| init_db()                                                | Creates all tables and indexes. Seeds default admin. Safe to call multiple times.                            |
| authenticate_user(username, password)                    | Returns user dict on success or None on failure. Separates username lookup from password check.              |
| register_user(username, password, role)                  | Registers a new user. Returns True on success. False if username taken. Raises ValueError for invalid inputs |
| get_all_users()                                          | Return list of all users (id, username, role) sorted alphabetically.                                         |
| update_user_role(user_id, new_role)                      | Changes a user's role. Returns True on success                                                               |
| delete_user(user_id)                                     | Deletes a user. Logs referencing them retain their records with user_id set to NULL                          |
| save_person_data(name, age, pob, address, pic, user_id)  | UPSERT- inserts new person or updates existing record matched by name                                        |
| get_person_data(name)                                    | Returns person dict by name or None if not found.                                                            |
| get_all_person_names()                                   | Returns sorted list of all person names. Used for training and watchlist dropdown                            |
| log_recognition_event(person, confidence, type, user_id) | Inserts one recognition even row. Timestamp is auto-set by the database                                      |
| get_recogntion_logs()                                    | Returns all logs newest first with username joined from users table.                                         |
| add_to_watchlist(person_name, reason, added_by)          | Adds person to watchlist. Returns false if already listed.                                                   |
| remove_from_watchlist(person_name)                       | Removes person from watchlist. Returns True on success.                                                      |
| is_on_watchlist(person_name)                             | Returns True if person is watchlisted. Called on every recognized face.                                      |
| get_watchlist()                                          | Returns all watclist entries with added_by username joined in                                                |
| trigger_alerts(name, confidence, event_type)             | Master alert function. Checks watchlist, enforces cooldown, fires SMS and alarm in daemon threads.           |

## main.py- class Reference

| Class              | Description                                                                                                                                            |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| LoginWindow        | Modal Toplevel window for login and user registration. Shown before the main app launches. Calls app_instance_callback(user_info) on successful login. |
| FaceRecognitionApp | Main application window. Manage all camera threads, recognition logic, frame display, button states, and alert triggering                              |
| AdminPanel         | Modal window for admin user management- view users, changes roles, delete accounts.                                                                    |
| WatchlistPanel     | Modal window for managing the alert watchlist- add persons with reasons, remove persons.                                                               |
| LogsViewer         | Modal window displaying all recognition log entries in a scrollable table                                                                              |

## Key methods in FaceRecognitionApp

| Method                            | Description                                                                                                               |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| init_ui                           | Builds the entire main window layout using Tkinter grid manager                                                           |
| start_capture_dataset()           | Validates RBAC and inputs, opens camera, starts dataset capture thread                                                    |
| \_capture_dataset_thread(…)       | Background: reads frames, detects faces with Haar cascade, saves crops, then schedules training                           |
| \_start_train_model_thread()      | Lauches train_model() in a daemon thread to prevent UI freeze                                                             |
| train_model()                     | Extracts DeepFace embeddings for all persons, fits SVM, saves model and encoder to disk.                                  |
| start_realtime_recognition()      | Opens camera and starts recognition thread and frame display loop.                                                        |
| \_realtime_recognition_thread()   | Background thread: continuous face detection, embedding extraction, SVM prediction, watchlist check, alert triggering.    |
| \_update_frame()                  | Main thread loop (every 10ms): reads frames from queue and displays them in the video label.                              |
| upload_image_for_recognition()    | Opens file dialog, processed single static image, shows result and triggers alerts if watchlisted                         |
| upload_video_for_recognition()    | Opens file dialog and starts video processing thread.                                                                     |
| \_process_video_thread(file_path) | Background thread: reads video file, analyses every 5<sup>th</sup> frame, builds summary, triggers alerts once per person |
| stop_all_processes()              | Resets all flags, joins dataset thread, releases camera, drains frame queue, re-enables buttons.                          |

# Configuration reference

## main.py constants

| Constant                | Default value                | Description                                                            |
| ----------------------- | ---------------------------- | ---------------------------------------------------------------------- |
| DATA_DIR                | 'data'                       | Folder where captured face images are stored                           |
| MODEL_SAVE_PATH         | 'face_recognition_model.pkl' | Filename for the saved SVM classifier                                  |
| LABEL_ENCODER_SAVE_PATH | 'label_encoder.pkl'          | Filename for the saved labelEncoder                                    |
| DETECTOR_BACKEND        | 'mtcnn'                      | deepFace face detector.<br><br>Options: mtcnn, opencv, sdd, retinaface |
| EMBEDDING_MODEL         | 'VGG-Face'                   | DeepFace embedding model.<br><br>Options: VGG-Face, Facenet, ArcFace   |
| CONFIDENCE_THRESHOLD    | 0.50                         | Minimum SVM confidence to label a person. Below this, is Unknown       |
| target_capture_count    | 200                          | Number of images captures per person per session                       |

## Adjusting the confidence threshold

The CONFIDENCE_THRESHOLD controls how certain the SVM must be before naming a person.

The trade-off is:

| Value | Effect                                                         | When to use                        |
| ----- | -------------------------------------------------------------- | ---------------------------------- |
| 0.50  | Lower bar- more recognitions, some false positives             | Investigative aid, lead generation |
| 0.65  | Balanced- good accuracy, fewer false positives                 | General security monitoring        |
| 0.80  | High bar- very few false positives, may miss some true matches | High stakes identification         |

# Limitations and future work

## Current limitations

| Limitaions                | Description                                                                                                                                     |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Webcam only               | Current implementation uses cv2.VideoCapture(0) for a local USB webcam. Real CCTV integration requires RTSP stream URLs                         |
| Single camera             | The system processes one camera stream at a time. Monitoring multiple CCTV cameras simultaneously requires architectural extension              |
| Training time             | With 200 images per person across many persons, training can take 10-15 minutes. The UI shows progress but cannot be used during this period    |
| Lighting sensitivity      | Recognition accuracy degrades in low light, which is common in CCTV environments. Consider adding image preprocessing for low light enhancement |
| Single alert recipient    | SMS alerts currently go to one phone number (ALERT_TO). Multiple officers would require extending the alert system                              |
| No face re-identification | If a known person is captured in a CCTV context without prior enrollment, they cannot be identified retrospectively.                            |

# Troubleshooting

| Problem                           | Solution                                                                                                                                                                                      |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Camera not opening                | Check that no other application is using the camera. Try closing browsers or video calling apps.                                                                                              |
| Model Load Error on startup       | The pkl files may be corrupted. Delete face_recognition_model.pkl and label_encoder.pkl then retrain                                                                                          |
| Training aborted: not enough data | The system needs at least 2 different persons captured. Capture a second person before training.                                                                                              |
| Everyone recognized as Unknown    | Confidence threshold may be too high, or the model was trained on very few images. Recapture with better lighting and more variety. Consider lowering CONFIDENCE_THRESHOLD.                   |
| SMS alert not sending             | Check terminal output for the specific error. Verify all four Twilio environment variables are set. Check Twilio account credits. On trial, verify the recipient number is a verified number. |
| Alarm not playing                 | Ensure alarm.wav exists in the project folder. Install pygame: pip install pygame. Check system audio is not muted                                                                            |

# Glossary

| Term                 | Definition                                                                                                                                                                      |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Embedding            | A list of numbers (vector) that mathematically represents a face. VGG-Face produces a 2622-dimensional embedding. Similar faces produce similar embeddings.                     |
| SVM                  | Support Vector Machine. A machine learning classifier that learns the optimal boundary between different classes (persons) in high-dimension space                              |
| Haar Cascade         | A classical face detection algorithm built into OpenCV. Fast enough for real-time use. Less accurate that deep learning detectors on low-quality images.                        |
| MTCNN                | Multi-task Cascaded Convolutional Networks. A deep learning face detector used by Deepface. More accurate than Haar cascade, especially for tilted or partially occluded faces. |
| UPSERT               | A database operation that inserts a new row if it does not exist, or updates the existing row if it does. Used in save_person_data() via ON CONFLICT DO UPDATE                  |
| RBAC                 | Role-Based Access Control. A security pattern where each user is assigned a role and each role has specific permissions. Used throughout Black_At_Face_Systems.                 |
| Daemon thread        | A background thread that is automatically killed when the main program exits. Used for SMS sending, alarm playback, and camera processing.                                      |
| bcrypt               | A password hashing algorithm designed to be slow, making brute force attacks impractical. Used for all password storage in the system.                                          |
| RTSP                 | Real Time Streaming Protocol, the network protocol used by IP CCTV cameras to stream video. Not yet implemented; current version uses local webcam                              |
| Confidence threshold | The minimum SVM probability score required to label a face with person's name. below this value the person is labeled Unknown                                                   |
| Twilio               | A cloud communications company providing an API for sending SMS messages. Used by Black_At_Face_Systems for real-time security alert                                            |