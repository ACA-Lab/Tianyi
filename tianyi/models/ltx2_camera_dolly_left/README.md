# LTX-2 Camera Control Dolly Left

Generate a clip on one A100. The first stage takes 20 steps at 512 × 320. A 2× spatial upscaler feeds a second three-step sampler. Both stages use the same fixture seed. The archived outputs contain 121 frames at 1024 × 640 and 24 fps. [Model release](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left/tree/75cdba2244db6e2934d06095dd8bb6efa33006f6) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx2_camera_dolly_left/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_camera_dolly_left/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.642156**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_camera_dolly_left
```
