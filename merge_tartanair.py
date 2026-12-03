import os, glob
import numpy as np
import cv2
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A3, landscape
from tqdm import tqdm

DATA_ROOT = "/media/hapq/TDATA/TartanAir"
EXTRA_ROOT = "/media/hapq/EXTRA_DATA/tartanair_stuff/TartanAir_extra"
SEQUENCE = "office/Easy/P000"
OUTPUT_PDF = f"{EXTRA_ROOT}/{SEQUENCE}/modalities.pdf"

seq_dir = os.path.join(DATA_ROOT, SEQUENCE)
extra_dir = os.path.join(EXTRA_ROOT, SEQUENCE)
modalities = ["image_left", "depth_left", "albedo_left", "shading_left", "normal_left"]
labels = ["RGB", "Depth", "Albedo", "Shading", "Normal"]
files = sorted(glob.glob(os.path.join(seq_dir, "image_left", "*.png")))


def load_vis(path, modality):
    if modality == "depth_left":
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Cannot read depth PNG: {path}")
        depth = depth.astype(np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        vis = np.zeros(depth.shape, dtype=np.uint8)
        if valid.any():
            lo, hi = np.percentile(depth[valid], [2, 98])
            if hi > lo:
                vis[valid] = np.clip(
                    (depth[valid] - lo) / (hi - lo) * 255, 0, 255
                ).astype(np.uint8)
        vis = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
        vis[~valid] = 0
        return Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

    if modality == "image_left":
        return Image.open(path).convert("RGB")

    if path.endswith(".npy"):
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.moveaxis(arr, 0, -1)
        arr = np.nan_to_num(arr).astype(np.float32)
        if arr.max() <= 1:
            arr *= 255
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB")

    return Image.open(path).convert("RGB")


def find_file(folder, filename):
    stem = os.path.splitext(filename)[0]
    suffix = "_depth" if os.path.basename(folder) == "depth_left" else ""
    for ext in (".png", ".npy", ".jpg", ".jpeg", ".exr"):
        path = os.path.join(folder, stem + suffix + ext)
        if os.path.isfile(path):
            return path
    return None


page_w, page_h = landscape(A3)
margin, label_w, gap = 24, 65, 10
thumb_w = (page_w - 2 * margin - label_w - 4 * gap) / 5
thumb_h = 150
row_h = thumb_h + 30
rows_per_page = int((page_h - 2 * margin) // row_h)

os.makedirs(os.path.dirname(OUTPUT_PDF), exist_ok=True)
pdf = canvas.Canvas(OUTPUT_PDF, pagesize=(page_w, page_h))
pdf.setTitle(f"TartanAir modalities: {SEQUENCE}")

for start in tqdm(range(0, len(files), rows_per_page), desc="PDF pages"):
    batch = files[start : start + rows_per_page]
    y_top = page_h - margin

    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(margin, y_top - 10, SEQUENCE)

    for j, label in enumerate(labels):
        x = margin + label_w + j * (thumb_w + gap)
        pdf.drawCentredString(x + thumb_w / 2, y_top - 25, label)

    for i, rgb_path in enumerate(batch):
        filename = os.path.basename(rgb_path)
        y = y_top - 35 - (i + 1) * row_h

        pdf.setFont("Helvetica", 7)
        pdf.drawString(margin, y + thumb_h / 2, os.path.splitext(filename)[0])

        for j, modality in enumerate(modalities):
            path = (
                rgb_path
                if modality == "image_left"
                else find_file(os.path.join(extra_dir, modality), filename)
            )

            if not path:
                if modality == "depth_left":
                    print(f"Depth missing: {filename}")
                continue

            try:
                img = load_vis(path, modality)
                img.thumbnail((int(thumb_w), thumb_h))
                x = margin + label_w + j * (thumb_w + gap)
                pdf.drawImage(
                    ImageReader(img),
                    x,
                    y,
                    width=thumb_w,
                    height=thumb_h,
                    preserveAspectRatio=True,
                    anchor="c",
                    mask="auto",
                )
            except Exception as e:
                print(f"Skipping {path}: {e}")

    pdf.showPage()

pdf.save()
print(f"Saved: {OUTPUT_PDF}")
