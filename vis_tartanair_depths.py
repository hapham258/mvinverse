import os, glob
import numpy as np
import cv2
from tqdm import tqdm

DATA_ROOT = "/media/hapq/TDATA/TartanAir"
OUTPUT_ROOT = "/media/hapq/EXTRA_DATA/tartanair_stuff/TartanAir_extra"
SEQUENCES = {"office/Easy/P000", "office/Easy/P001"}

for depth_dir in sorted(glob.glob(f"{DATA_ROOT}/*/*/*/depth_left")):
    sequence = os.path.relpath(os.path.dirname(depth_dir), DATA_ROOT)
    if sequence not in SEQUENCES:
        continue

    for path in tqdm(sorted(glob.glob(f"{depth_dir}/*.npy")), desc=sequence):
        depth = np.load(path).astype(np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            continue

        lo, hi = np.percentile(depth[valid], [2, 98])
        vis = np.zeros(depth.shape, dtype=np.uint8)
        vis[valid] = np.clip((depth[valid] - lo) / (hi - lo + 1e-8) * 255, 0, 255).astype(np.uint8)
        vis = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
        vis[~valid] = 0

        rel = os.path.relpath(path, DATA_ROOT)
        out = os.path.join(OUTPUT_ROOT, rel.replace(".npy", ".png"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, vis)

print("Done.")