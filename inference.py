"""
inference.py  -  Map Stitching + Visual QA
Run with:
    python inference.py --test_dir <absolute_path_to_test_dir>
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# 1. PATCH LOADING
# ──────────────────────────────────────────────────────────────────────

def load_patches(patches_dir: Path) -> dict:
    paths = sorted(
        patches_dir.glob("*.png"),
        key=lambda p: int(p.stem.split("_")[-1])
    )
    patches = {}
    for p in paths:
        pid = int(p.stem.split("_")[-1])
        img = cv2.imread(str(p))
        if img is None:
            log.warning(f"Could not read {p}, skipping.")
            continue
        patches[pid] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    log.info(f"Loaded {len(patches)} patches from {patches_dir}")
    return patches


# ──────────────────────────────────────────────────────────────────────
# 2. ROTATION HELPERS (multiples of 90 only)
# ──────────────────────────────────────────────────────────────────────

def get_rotations(img: np.ndarray):
    return [img, np.rot90(img, 1), np.rot90(img, 2), np.rot90(img, 3)]

def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


# ──────────────────────────────────────────────────────────────────────
# 3. OVERLAP SCORING (pixel-strip MSE, overlap 24-64px)
# ──────────────────────────────────────────────────────────────────────

MIN_OV = 24
MAX_OV = 64

def find_overlap_ncc(img1, img2, direction, min_ov=MIN_OV, max_ov=MAX_OV):
    g1 = to_gray(img1).astype(np.float32) / 255.0
    g2 = to_gray(img2).astype(np.float32) / 255.0
    h, w = g1.shape
    best_score = float("inf")
    best_ov = min_ov

    if direction == "right":
        cap = min(max_ov, w - 1)
        for ov in range(min_ov, cap + 1):
            score = float(np.mean((g1[:, w-ov:] - g2[:, :ov]) ** 2))
            if score < best_score:
                best_score, best_ov = score, ov

    elif direction == "down":
        cap = min(max_ov, h - 1)
        for ov in range(min_ov, cap + 1):
            score = float(np.mean((g1[h-ov:, :] - g2[:ov, :]) ** 2))
            if score < best_score:
                best_score, best_ov = score, ov

    return best_ov, best_score


# ──────────────────────────────────────────────────────────────────────
# 4. PRECOMPUTE ALL PAIRWISE SCORES
# ──────────────────────────────────────────────────────────────────────

def precompute_scores(patches: dict) -> dict:
    log.info("Precomputing pairwise overlap scores ...")
    pids = list(patches.keys())
    scores = {}
    rotated = {pid: get_rotations(patches[pid]) for pid in pids}

    for pid1 in tqdm(pids, desc="Scoring"):
        for pid2 in pids:
            if pid1 == pid2:
                continue
            for rot1 in range(4):
                img1 = rotated[pid1][rot1]
                for rot2 in range(4):
                    img2 = rotated[pid2][rot2]
                    for direction in ("right", "down"):
                        ov, sc = find_overlap_ncc(img1, img2, direction)
                        scores[(pid1, rot1, pid2, rot2, direction)] = (ov, sc)

    log.info(f"Computed {len(scores)} scores.")
    return scores


# ──────────────────────────────────────────────────────────────────────
# 5. GRID SOLVER — BFS from patch_0 (always top-left)
# ──────────────────────────────────────────────────────────────────────

def _lookup(scores, pid_anchor, rot_anchor, direction, pid2, rot2):
    if direction in ("right", "down"):
        key = (pid_anchor, rot_anchor, pid2, rot2, direction)
    else:
        flip = {"left": "right", "up": "down"}
        key  = (pid2, rot2, pid_anchor, rot_anchor, flip[direction])
    return scores.get(key, (MIN_OV, float("inf")))

def _neighbours(r, c):
    return {
        "right": (r, c+1),
        "down":  (r+1, c),
        "left":  (r, c-1),
        "up":    (r-1, c),
    }

def solve_grid(patches: dict, scores: dict) -> tuple:
    from heapq import heappush, heappop

    pids = list(patches.keys())
    n    = len(pids)
    log.info(f"Solving grid for {n} patches ...")

    grid     = {(0, 0): (0, 0)}
    placed   = {0}
    overlaps = {}

    def push_candidates(r, c, pid, rot):
        for dir_name, (nr, nc) in _neighbours(r, c).items():
            if (nr, nc) in grid:
                continue
            for pid2 in pids:
                if pid2 in placed:
                    continue
                for rot2 in range(4):
                    ov, sc = _lookup(scores, pid, rot, dir_name, pid2, rot2)
                    heappush(heap, (sc, nr, nc, pid2, rot2))

    heap = []
    push_candidates(0, 0, 0, 0)

    opposite = {"right": "left", "down": "up", "left": "right", "up": "down"}

    while heap and len(placed) < n:
        sc, nr, nc, pid2, rot2 = heappop(heap)

        if (nr, nc) in grid or pid2 in placed:
            continue

        total_sc = 0.0
        n_nb     = 0
        cell_ovs = {}

        for dir_name, (ar, ac) in {
            "right": (nr, nc-1),
            "down":  (nr-1, nc),
            "left":  (nr, nc+1),
            "up":    (nr+1, nc),
        }.items():
            if (ar, ac) not in grid:
                continue
            pid_n, rot_n = grid[(ar, ac)]
            ov, s = _lookup(scores, pid_n, rot_n, opposite[dir_name], pid2, rot2)
            total_sc += s
            n_nb     += 1
            cell_ovs[((ar, ac), (nr, nc))] = ov

        avg_sc = total_sc / max(n_nb, 1)

        if avg_sc <= 0.05:
            grid[(nr, nc)]  = (pid2, rot2)
            placed.add(pid2)
            overlaps.update(cell_ovs)
            push_candidates(nr, nc, pid2, rot2)

    remaining = [p for p in pids if p not in placed]
    if remaining:
        log.warning(f"{len(remaining)} patches unplaced — appending.")
        max_row = max(k[0] for k in grid) + 2
        grid_sz = max(k[1] for k in grid) + 1
        for i, pid in enumerate(remaining):
            grid[(max_row, i % max(grid_sz, 1))] = (pid, 0)

    log.info(f"Placed {len(placed)}/{n} patches.")
    return grid, overlaps


# ──────────────────────────────────────────────────────────────────────
# 6. COMPOSE FINAL MAP
# ──────────────────────────────────────────────────────────────────────

def compose_map(patches: dict, grid: dict, overlaps: dict) -> np.ndarray:
    h_patch, w_patch = next(iter(patches.values())).shape[:2]

    rows    = sorted(set(k[0] for k in grid))
    cols    = sorted(set(k[1] for k in grid))
    row_idx = {r: i for i, r in enumerate(rows)}
    col_idx = {c: i for i, c in enumerate(cols)}

    horiz_ovs, vert_ovs = [], []
    for ((r1, c1), (r2, c2)), ov in overlaps.items():
        if r2 == r1 and c2 == c1+1:
            horiz_ovs.append(ov)
        elif r2 == r1+1 and c2 == c1:
            vert_ovs.append(ov)

    ov_w = int(np.median(horiz_ovs)) if horiz_ovs else MIN_OV
    ov_h = int(np.median(vert_ovs))  if vert_ovs  else MIN_OV
    log.info(f"Median overlaps — H: {ov_w}px  V: {ov_h}px")

    step_w   = w_patch - ov_w
    step_h   = h_patch - ov_h
    canvas_w = step_w * len(cols) + ov_w
    canvas_h = step_h * len(rows) + ov_h

    canvas  = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
    weights = np.zeros((canvas_h, canvas_w, 1), dtype=np.float64)
    rotated = {pid: get_rotations(patches[pid]) for pid in patches}

    for (r, c), (pid, rot) in grid.items():
        img = rotated[pid][rot].astype(np.float64)
        y   = row_idx[r] * step_h
        x   = col_idx[c] * step_w
        y2  = min(y + h_patch, canvas_h)
        x2  = min(x + w_patch, canvas_w)
        canvas [y:y2, x:x2] += img[:y2-y, :x2-x]
        weights[y:y2, x:x2] += 1.0

    result = np.clip(canvas / np.maximum(weights, 1.0), 0, 255).astype(np.uint8)
    log.info(f"Final map shape: {result.shape}")
    return result


# ──────────────────────────────────────────────────────────────────────
# 7. FULL STITCH PIPELINE
# ──────────────────────────────────────────────────────────────────────

def stitch_map(patches: dict) -> np.ndarray:
    if len(patches) == 1:
        return patches[0]
    scores         = precompute_scores(patches)
    grid, overlaps = solve_grid(patches, scores)
    return compose_map(patches, grid, overlaps)


# ──────────────────────────────────────────────────────────────────────
# 8. VISUAL QA — Qwen2.5-VL-7B-Instruct (loaded from local path)
# ──────────────────────────────────────────────────────────────────────

DEFAULT_MODEL_PATH = "./qwen2_5_vl_7b"

def load_qwen_model(model_path=DEFAULT_MODEL_PATH):
    from transformers import (
        Qwen2_5_VLForConditionalGeneration,
        AutoProcessor,
        BitsAndBytesConfig,
    )
    import torch

    log.info(f"Loading Qwen2.5-VL-7B from {model_path} ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False,
    )
    log.info("Model loaded.")
    return model, processor


def answer_question(model, processor, map_img, row):
    from qwen_vl_utils import process_vision_info
    import torch

    question = row["question"]
    opts     = {k: str(row[f"option_{k}"]) for k in range(1, 5)}

    prompt = (
        "You are a map-reading expert.\n"
        "Study the map image carefully, then answer the multiple-choice question.\n"
        "Reply with ONLY the digit 1, 2, 3, or 4. No explanation.\n\n"
        f"Question: {question}\n"
        f"1. {opts[1]}\n2. {opts[2]}\n3. {opts[3]}\n4. {opts[4]}\n\n"
        "Answer:"
    )

    pil_full = Image.fromarray(map_img)
    h, w     = map_img.shape[:2]
    scale    = min(1024 / max(h, w), 1.0)
    pil_img  = pil_full.resize(
        (max(1, int(w*scale)), max(1, int(h*scale))), Image.LANCZOS
    )

    messages = [{"role": "user", "content": [
        {"type": "image", "image": pil_img},
        {"type": "text",  "text":  prompt},
    ]}]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=16,
            do_sample=False, temperature=None, top_p=None,
        )

    decoded = processor.decode(
        out[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()
    torch.cuda.empty_cache()

    log.info(f"  Raw output: '{decoded}'")
    for ch in decoded:
        if ch in "1234":
            return int(ch)

    log.warning(f"  Could not parse '{decoded}' — returning 5 (skip).")
    return 5


# ──────────────────────────────────────────────────────────────────────
# 9. ENTRY POINT
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir",   type=str, required=True,
                        help="Absolute path to directory containing patches/ and test.csv")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH,
                        help="Path to downloaded Qwen2.5-VL-7B weights")
    args = parser.parse_args()

    test_dir    = Path(args.test_dir)
    patches_dir = test_dir / "patches"
    test_csv    = test_dir / "test.csv"

    if not patches_dir.exists():
        log.error(f"patches/ not found in {test_dir}"); sys.exit(1)
    if not test_csv.exists():
        log.error(f"test.csv not found in {test_dir}"); sys.exit(1)

    patches = load_patches(patches_dir)
    test_df = pd.read_csv(test_csv)
    log.info(f"Loaded {len(test_df)} questions.")

    log.info("Stitching map ...")
    map_img = stitch_map(patches)
    # Save in current working directory, NOT test_dir
    Image.fromarray(map_img).save("stitched_map.png")
    log.info(f"Stitched map saved, shape={map_img.shape}")

    model, processor = load_qwen_model(args.model_path)

    # Auto-detect question ID column
    id_col = None
    for candidate in ["id", "question_id", "question_num", "qid"]:
        if candidate in test_df.columns:
            id_col = candidate
            break
    if id_col is None:
        id_col = test_df.columns[0]
    log.info(f"Using '{id_col}' as question ID column")

    results = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="VQA"):
        qid = row[id_col]
        log.info(f"Q [{qid}]: {str(row['question'])[:100]}")
        ans = answer_question(model, processor, map_img, row)
        log.info(f"  → {ans}")
        results.append({"id": qid, "question_num": qid, "option": ans})

    # Save in current working directory, NOT test_dir
    sub_df = pd.DataFrame(results)
    sub_df.to_csv("submission.csv", index=False)
    log.info("Saved submission.csv")
    print(sub_df)
