"""
visualise_svm.py
Generates SVM classification boundary visualisation for the research report.
Loads the trained model and captured images, reduces embeddings to 2D with PCA,
then plots the decision regions and class clusters.
Run: python visualise_svm.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import pickle
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from deepface import DeepFace

# ── Load trained model ────────────────────────────────────────
with open("face_recognition_model.pkl",  "rb") as f:
    model = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

print("Model loaded.")
print(f"Persons in model: {list(label_encoder.classes_)}")

DATA_DIR        = "data"
EMBEDDING_MODEL = "VGG-Face"       # match your system setting
DETECTOR_BACKEND = "mtcnn"   # match your system setting
OUTPUT_FOLDER   = "report_figures"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── Re-extract embeddings for all enrolled persons ────────────
representations = []
labels          = []

print("\nExtracting embeddings for all persons...")
for person_name in label_encoder.classes_:
    person_dir = os.path.join(DATA_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    count = 0
    for img_name in sorted(os.listdir(person_dir)):
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        if count >= 30:   # use 30 images per person for speed
            break
        img_path = os.path.join(person_dir, img_name)
        try:
            objs = DeepFace.represent(img_path, model_name=EMBEDDING_MODEL,
                                       detector_backend=DETECTOR_BACKEND,
                                       enforce_detection=False)
            if objs:
                representations.append(objs[0]["embedding"])
                labels.append(person_name)
                count += 1
        except Exception as e:
            pass
    print(f"  {person_name}: {count} embeddings extracted")

X = np.array(representations)
y = label_encoder.transform(labels)
print(f"\nTotal embeddings: {len(X)}")

# ── Reduce to 2D with PCA ─────────────────────────────────────
print("Reducing to 2D with PCA...")
pca    = PCA(n_components=2, random_state=42)
X_2d   = pca.fit_transform(X)
var_explained = pca.explained_variance_ratio_ * 100
print(f"Variance explained by 2 components: {var_explained.sum():.1f}%")

# ── Fit a 2D SVM purely for boundary visualisation ───────────
# Uses the same kernel='linear' as main.py (SVC(kernel='linear', probability=True))
# C=1.0 is kept simple for the 2-D projection; the real model uses the same default.
from sklearn.svm import SVC
svm_2d = SVC(kernel='linear', C=1.0, probability=True)
svm_2d.fit(X_2d, y)

# ── Plot 1: Decision boundary with scatter ────────────────────
n_classes = len(label_encoder.classes_)
palette   = ['#4C72B0','#DD8452','#55A868','#C44E52',
             '#8172B2','#937860','#DA8BC3','#8C8C8C']
colors    = palette[:n_classes]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle(f"Linear Kernel SVM Classification Boundary Visualisation\n"
             f"(PCA projection — {var_explained.sum():.1f}% variance explained)",
             fontsize=13, fontweight='bold')

# Create mesh for decision regions
x_min, x_max = X_2d[:,0].min() - 1, X_2d[:,0].max() + 1
y_min, y_max = X_2d[:,1].min() - 1, X_2d[:,1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))
Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Background decision regions (very light)
bg_colors = [c + '30' for c in colors]   # 30 = ~19% alpha hex
bg_cmap   = ListedColormap(bg_colors)
axes[0].contourf(xx, yy, Z, alpha=0.25,
                  levels=np.arange(-0.5, n_classes, 1),
                  cmap=bg_cmap)

# Decision boundary lines
axes[0].contour(xx, yy, Z, levels=np.arange(-0.5, n_classes, 1),
                linewidths=0.8, colors='white', alpha=0.6)

# Scatter each person's cluster
for i, person_name in enumerate(label_encoder.classes_):
    mask = y == i
    axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=colors[i], s=35, edgecolors='white',
                    linewidths=0.4, alpha=0.85, label=person_name,
                    zorder=3)

axes[0].set_title("Linear Kernel SVM — Decision regions and embedding clusters",
                   fontsize=11)
axes[0].set_xlabel(f"PCA component 1 ({var_explained[0]:.1f}% var)")
axes[0].set_ylabel(f"PCA component 2 ({var_explained[1]:.1f}% var)")
axes[0].legend(fontsize=9, loc='best',
               framealpha=0.8, edgecolor='gray')
axes[0].grid(alpha=0.2)

# ── Plot 2: Probability confidence map for one class ─────────
# Shows where the SVM is most confident about person 0
Z_prob = svm_2d.predict_proba(
    np.c_[xx.ravel(), yy.ravel()])[:,0].reshape(xx.shape)

im = axes[1].contourf(xx, yy, Z_prob, levels=20, cmap='RdYlGn', alpha=0.9)
axes[1].contour(xx, yy, Z_prob, levels=[0.65],
                linewidths=1.5, colors='black',
                linestyles='--')
plt.colorbar(im, ax=axes[1], label='P(person = class 0)')

for i, person_name in enumerate(label_encoder.classes_):
    mask = y == i
    axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=colors[i], s=30, edgecolors='white',
                    linewidths=0.4, alpha=0.8, label=person_name,
                    zorder=3)

axes[1].set_title(f"Confidence map — dashed line = 0.65 threshold\n"
                  f"(class 0 = {label_encoder.classes_[0]})",
                   fontsize=11)
axes[1].set_xlabel(f"PCA component 1 ({var_explained[0]:.1f}% var)")
axes[1].set_ylabel(f"PCA component 2 ({var_explained[1]:.1f}% var)")
axes[1].legend(fontsize=9, loc='best', framealpha=0.8)
axes[1].grid(alpha=0.2)

plt.tight_layout()
path = f"{OUTPUT_FOLDER}/fig_svm_boundary.png"
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {path}")
print("Done. Check the report_figures/ folder.")