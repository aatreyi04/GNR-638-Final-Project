# GNR638 Project 1 — Map Stitching + Visual QA

## Environment
| Property | Value |
|---|---|
| Conda env name | `gnr_project_env` |
| Python version | 3.11 |
| CUDA | 12.6 (PyTorch cu124 wheel) |
| GPU | L40s 48GB VRAM |

## Approach
1. Load patches — `patch_0` is always top-left anchor (rot=0)
2. Precompute pairwise MSE overlap scores for all patches × 4 rotations × 2 directions
3. Best-first BFS grid solver to reconstruct the full map with overlap blending
4. Qwen2.5-VL-7B-Instruct (4-bit NF4 quantized, loaded from local path) answers MCQ questions

## Grading Commands
```bash
cd ./your_directory
bash setup.bash
conda activate gnr_project_env
python inference.py --test_dir <absolute_path_to_test_dir>
```

## File Structure
```
your_directory/
├── inference.py        # main pipeline
├── setup.bash          # env setup + model download
├── requirements.txt    # dependencies
├── README.md           # this file
└── qwen2_5_vl_7b/     # model weights (downloaded by setup.bash)
```

## Output
- `submission.csv` — saved in current working directory (not test_dir)
- `stitched_map.png` — saved in current working directory

## References
- Qwen2.5-VL: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
- HuggingFace Transformers: https://github.com/huggingface/transformers
- OpenCV: https://opencv.org/
- BitsAndBytes: https://github.com/TimDettmers/bitsandbytes
