# LTX-2 Camera Control Dolly Right

Generate a clip on one A100. The A100 run used 28 Euler steps at CFG 4 and tiled VAE decoding on CPU. The archived outputs contain 49 frames at 512 × 320 and 24 fps. [Model release](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Right/tree/0c0a2f9fd886da63f5954b220de0d6f034f4056d) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx2_camera_dolly_right/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_camera_dolly_right/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.677307**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_camera_dolly_right
```
