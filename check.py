from deepface import DeepFace
import os

img = "data/onyango/onyango_050.jpg"  # any image from your dataset

obj = DeepFace.represent(
    img,
    model_name="VGG-Face",
    detector_backend="mtcnn",
    enforce_detection=False
)

print(f"Embedding dimensions: {len(obj[0]['embedding'])}")