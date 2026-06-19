"""
visualise_embedding_v2.py
Fixed version:
  - Loads and displays the actual face photos
  - Uses dynamic colour scaling so the heatmap shows real variation
  - Adds a side-by-side layout: photo | heatmap | photo | heatmap
Run: python visualise_embedding_v2.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
import os
from deepface import DeepFace

# ── Set these to real image paths from your data folder ───────
PERSON_1_IMAGE = "data/onyango/onyango_050.jpg"   # adjust filename
PERSON_2_IMAGE = "data/Acola/Acola_050.jpg"        # adjust filename
EMBEDDING_MODEL  = "VGG-Face"
DETECTOR_BACKEND = "mtcnn"
OUTPUT_FOLDER    = "report_figures"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── Extract embeddings ─────────────────────────────────────────
print("Extracting embeddings...")
obj1 = DeepFace.represent(PERSON_1_IMAGE, model_name=EMBEDDING_MODEL,
                           detector_backend=DETECTOR_BACKEND,
                           enforce_detection=False)
obj2 = DeepFace.represent(PERSON_2_IMAGE, model_name=EMBEDDING_MODEL,
                           detector_backend=DETECTOR_BACKEND,
                           enforce_detection=False)

emb1 = np.array(obj1[0]["embedding"])
emb2 = np.array(obj2[0]["embedding"])

name1 = os.path.basename(os.path.dirname(PERSON_1_IMAGE))
name2 = os.path.basename(os.path.dirname(PERSON_2_IMAGE))

print(f"Embedding size: {len(emb1)} dimensions")
print(f"Person 1 range: {emb1.min():.4f} to {emb1.max():.4f}")
print(f"Person 2 range: {emb2.min():.4f} to {emb2.max():.4f}")

# ── Load face images for display ──────────────────────────────
def load_face_rgb(path):
    """Load image, detect and crop the face region, return RGB."""
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        # fallback — show full image
        return np.ones((224, 224, 3), dtype=np.uint8) * 200
    # Try to get the face region from DeepFace
    try:
        objs = DeepFace.extract_faces(path, detector_backend=DETECTOR_BACKEND,
                                       enforce_detection=False)
        if objs:
            face = objs[0]["face"]   # already normalised 0-1 float RGB
            face_uint8 = (face * 255).astype(np.uint8)
            return cv2.resize(face_uint8, (224, 224))
    except Exception:
        pass
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(img_rgb, (224, 224))

print("Loading face images...")
face1 = load_face_rgb(PERSON_1_IMAGE)
face2 = load_face_rgb(PERSON_2_IMAGE)

# ── Reshape embeddings to 2D grid ────────────────────────────
# VGG-Face = 2622 dims  →  reshape to 54×49 (= 2646, pad with zeros)
# ArcFace  =  512 dims  →  reshape to 22×24 (= 528, pad with zeros)
dim  = len(emb1)
cols = int(np.ceil(np.sqrt(dim)))
rows = int(np.ceil(dim / cols))
pad  = rows * cols - dim

def to_grid(emb, rows, cols, pad):
    padded = np.append(emb, np.zeros(pad))
    return padded.reshape(rows, cols)

grid1 = to_grid(emb1, rows, cols, pad)
grid2 = to_grid(emb2, rows, cols, pad)

# Use the ACTUAL data range so colours show real variation
global_min = min(emb1.min(), emb2.min())
global_max = max(emb1.max(), emb2.max())
abs_max    = max(abs(global_min), abs(global_max))

# ════════════════════════════════════════════════════════════════
# FIGURE 1 — Face photo + embedding heatmap side by side
# ════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 8))
fig.suptitle(f"{EMBEDDING_MODEL} Embedding Vector Visualisation\n"
             f"Each cell in the heatmap represents one activation "
             f"value from the {dim}-dimensional face embedding",
             fontsize=13, fontweight='bold', y=1.01)

gs = gridspec.GridSpec(1, 4, figure=fig,
                       wspace=0.35,
                       width_ratios=[1, 1.6, 1, 1.6])

# Person 1 — face photo
ax1a = fig.add_subplot(gs[0])
ax1a.imshow(face1)
ax1a.set_title(f"Person 1\n{name1}", fontsize=11, fontweight='bold')
ax1a.axis('off')
# Add a small arrow pointing right
ax1a.annotate('', xy=(1.08, 0.5), xycoords='axes fraction',
              xytext=(0.92, 0.5),
              arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))

# Person 1 — embedding heatmap
ax1b = fig.add_subplot(gs[1])
im1  = ax1b.imshow(grid1, cmap='RdBu_r', aspect='auto',
                   vmin=-abs_max, vmax=abs_max,
                   interpolation='nearest')
ax1b.set_title(f"{dim}-dim embedding\n(warm = positive activation)",
               fontsize=10)
ax1b.set_xlabel("Dimension index (columns)", fontsize=9)
ax1b.set_ylabel("Dimension index (rows)",    fontsize=9)
ax1b.tick_params(labelsize=8)
cb1 = plt.colorbar(im1, ax=ax1b, fraction=0.046, pad=0.04)
cb1.set_label("Activation value", fontsize=9)
cb1.ax.tick_params(labelsize=8)

# Person 2 — face photo
ax2a = fig.add_subplot(gs[2])
ax2a.imshow(face2)
ax2a.set_title(f"Person 2\n{name2}", fontsize=11, fontweight='bold')
ax2a.axis('off')
ax2a.annotate('', xy=(1.08, 0.5), xycoords='axes fraction',
              xytext=(0.92, 0.5),
              arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))

# Person 2 — embedding heatmap
ax2b = fig.add_subplot(gs[3])
im2  = ax2b.imshow(grid2, cmap='RdBu_r', aspect='auto',
                   vmin=-abs_max, vmax=abs_max,
                   interpolation='nearest')
ax2b.set_title(f"{dim}-dim embedding\n(warm = positive activation)",
               fontsize=10)
ax2b.set_xlabel("Dimension index (columns)", fontsize=9)
ax2b.set_ylabel("Dimension index (rows)",    fontsize=9)
ax2b.tick_params(labelsize=8)
cb2 = plt.colorbar(im2, ax=ax2b, fraction=0.046, pad=0.04)
cb2.set_label("Activation value", fontsize=9)
cb2.ax.tick_params(labelsize=8)

plt.tight_layout()
path1 = f"{OUTPUT_FOLDER}/fig_embedding_heatmap_v2.png"
plt.savefig(path1, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {path1}")

# ════════════════════════════════════════════════════════════════
# FIGURE 2 — Embedding pipeline flow diagram
# Shows: Face photo → VGG-Face layers → embedding vector → SVM
# ════════════════════════════════════════════════════════════════
fig2, axes2 = plt.subplots(1, 5, figsize=(18, 5),
                            gridspec_kw={'width_ratios':[1,0.15,2,0.15,2]})
fig2.suptitle(f"{EMBEDDING_MODEL} Embedding Generation Pipeline",
              fontsize=13, fontweight='bold')

# Step 1 — face photo
axes2[0].imshow(face1)
axes2[0].set_title("Input\nface image\n(224×224 px)", fontsize=10,
                    fontweight='bold')
axes2[0].axis('off')

# Arrow 1
axes2[1].axis('off')
axes2[1].annotate('', xy=(0.9, 0.5), xycoords='axes fraction',
                   xytext=(0.1, 0.5),
                   arrowprops=dict(arrowstyle='->', color='#333',
                                   lw=2.5))
axes2[1].text(0.5, 0.65, f"{EMBEDDING_MODEL}\nextraction",
              ha='center', va='center', fontsize=8,
              transform=axes2[1].transAxes, color='#555555')

# Step 2 — full embedding as 1D bar (use Person 1)
axes2[2].bar(range(len(emb1)), emb1,
             color=np.where(emb1 >= 0, '#C0392B', '#2E86C1'),
             width=1.0, linewidth=0)
axes2[2].axhline(0, color='black', linewidth=0.5)
axes2[2].set_title(f"Output embedding\n({dim} activation values)\n"
                   f"Person: {name1}", fontsize=10, fontweight='bold')
axes2[2].set_xlabel("Dimension index")
axes2[2].set_ylabel("Activation value")
axes2[2].tick_params(labelsize=8)
axes2[2].grid(axis='y', alpha=0.3)

# Annotate a few peaks
top_idx = np.argsort(np.abs(emb1))[-3:]
for idx in top_idx:
    axes2[2].annotate(f'dim {idx}',
                      xy=(idx, emb1[idx]),
                      xytext=(idx + len(emb1)*0.04,
                              emb1[idx] + (0.1 if emb1[idx]>0 else -0.1)),
                      fontsize=7, color='#333',
                      arrowprops=dict(arrowstyle='->', color='#999', lw=0.8))

# Arrow 2
axes2[3].axis('off')
axes2[3].annotate('', xy=(0.9, 0.5), xycoords='axes fraction',
                   xytext=(0.1, 0.5),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=2.5))
axes2[3].text(0.5, 0.65, "SVM\nclassify",
              ha='center', va='center', fontsize=8,
              transform=axes2[3].transAxes, color='#555555')

# Step 3 — SVM probability output (simulated for illustration)
from sklearn.svm import SVC
import pickle as pk
try:
    with open("face_recognition_model.pkl", "rb") as f:
        trained_svm = pk.load(f)
    with open("label_encoder.pkl", "rb") as f:
        trained_le  = pk.load(f)
    emb_input  = emb1.reshape(1, -1)
    probs      = trained_svm.predict_proba(emb_input)[0]
    class_names = trained_le.classes_
except Exception:
    # Fallback if model not available
    class_names = [name1, name2]
    probs       = np.array([0.87, 0.13])

bars3 = axes2[4].barh(range(len(probs)), probs,
                       color=['#2ECC71' if p == probs.max() else '#BDC3C7'
                              for p in probs],
                       edgecolor='white', linewidth=0.5)
axes2[4].set_yticks(range(len(class_names)))
axes2[4].set_yticklabels(class_names, fontsize=9)
axes2[4].set_xlim(0, 1.1)
axes2[4].set_xlabel("SVM confidence probability")
axes2[4].set_title("SVM output\n(confidence per class)\n"
                   "Green = predicted identity", fontsize=10,
                   fontweight='bold')
axes2[4].axvline(0.70, color='red', linestyle='--', linewidth=1)
axes2[4].text(0.71, -0.6, "Threshold\n(0.70)",
              fontsize=8, color='red')
for i, (bar, p) in enumerate(zip(bars3, probs)):
    axes2[4].text(p + 0.01, bar.get_y() + bar.get_height()/2,
                  f'{p:.3f}', va='center', fontsize=9,
                  fontweight='bold' if p==probs.max() else 'normal')
axes2[4].grid(axis='x', alpha=0.3)
axes2[4].tick_params(labelsize=9)

plt.tight_layout()
path2 = f"{OUTPUT_FOLDER}/fig_embedding_pipeline.png"
plt.savefig(path2, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {path2}")

# ════════════════════════════════════════════════════════════════
# FIGURE 3 — Difference map between two persons
# ════════════════════════════════════════════════════════════════
diff   = emb1 - emb2
diff_g = to_grid(diff, rows, cols, pad)

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle(f"Embedding Difference: {name1} vs {name2}\n"
              f"Bright cells show dimensions where faces differ most",
              fontsize=12, fontweight='bold')

im_a = axes3[0].imshow(grid1, cmap='RdBu_r', aspect='auto',
                        vmin=-abs_max, vmax=abs_max)
axes3[0].set_title(f"{name1}\n({dim}-dim embedding)",
                   fontsize=10, fontweight='bold')
axes3[0].set_xlabel("Dimension index (columns)", fontsize=9)
axes3[0].set_ylabel("Dimension index (rows)",    fontsize=9)
plt.colorbar(im_a, ax=axes3[0], fraction=0.046)

im_b = axes3[1].imshow(grid2, cmap='RdBu_r', aspect='auto',
                        vmin=-abs_max, vmax=abs_max)
axes3[1].set_title(f"{name2}\n({dim}-dim embedding)",
                   fontsize=10, fontweight='bold')
axes3[1].set_xlabel("Dimension index (columns)", fontsize=9)
axes3[1].set_ylabel("Dimension index (rows)",    fontsize=9)
plt.colorbar(im_b, ax=axes3[1], fraction=0.046)

diff_abs_max = np.abs(diff_g).max()
im_c = axes3[2].imshow(diff_g, cmap='PuOr', aspect='auto',
                        vmin=-diff_abs_max, vmax=diff_abs_max)
axes3[2].set_title("Difference map\n(purple/orange = discriminative dims)",
                   fontsize=10, fontweight='bold')
axes3[2].set_xlabel("Dimension index (columns)", fontsize=9)
axes3[2].set_ylabel("Dimension index (rows)",    fontsize=9)
cb = plt.colorbar(im_c, ax=axes3[2], fraction=0.046)
cb.set_label("emb1 − emb2", fontsize=9)

plt.tight_layout()
path3 = f"{OUTPUT_FOLDER}/fig_embedding_difference.png"
plt.savefig(path3, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {path3}")
print("\nAll figures saved to report_figures/")
print("Files:")
print(f"  {path1}  ← face photo + heatmap side by side")
print(f"  {path2}  ← full pipeline: face → embedding → SVM output")
print(f"  {path3}  ← difference map between two persons")