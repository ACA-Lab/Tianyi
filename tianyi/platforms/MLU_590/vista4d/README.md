# Vista4D on MLU590

Vista4D reshoots a source video from a new camera path using a 4D point cloud. This entry uses the 384p checkpoint with Wan2.1 T2V 14B to produce 49 frames at 672 × 384. It uses 50 steps, guidance 5 and sigma shift 5. [Vista4D weights](https://huggingface.co/Eyeline-Labs/Vista4D/tree/3d0fe1be36c1dbc82fd168c860c1e5a2638b7ead)

Use the shared `tianyi:mlu590-comfyui` image. Place the metadata CSV, source reconstructions and camera paths under `TIANYI_OUTPUT_DIR`, which is mounted at `/outputs`. The point-cloud render runs on the CPU before video generation on MLU590.

```sh
tianyi/platforms/MLU_590/vista4d/run.sh \
  --metadata /outputs/metadata.csv \
  --reconstruction-dir /outputs/recon_and_seg \
  --camera-dir /outputs/cameras --output-dir /outputs
```

```sh
python3 evaluation/vista4d_camera/evaluate_MLU590.py --model vista4d
```

Evaluation downloads the author's dataset, selects the same 15 cameras and seeds as A100, and compares each prompt to frames 0, 24 and 48 using CLIP ViT-L/14 on MLU590. The mean text-alignment score was **0.27772** on MLU590 and **0.27784** on A100. [Evaluation dataset](https://huggingface.co/datasets/Eyeline-Labs/Vista4D-Eval-Data/tree/f084674c1acfc6b9316b1391b50472e76de32997)
