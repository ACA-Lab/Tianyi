# THUDM CogVideoX-2B on MLU590

CogVideoX-2B generates short videos from text. The FP16 checkpoint uses the original model and sequential CPU offload setup and VAE tiling and slicing. It generates 49 frames at 720 × 480 with 50 DDIM steps and guidance 6, then writes H.264 video at 8 FPS. [Checkpoint](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) · [Settings](../../../models/thudm_cogvideox_2b/config.json)

```bash
bash tianyi/platforms/MLU_590/thudm_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/thudm_cogvideox_2b/swimmer.mp4
```

The 15-prompt VBench T2V run averaged **0.670741** across 16 dimensions on MLU590 and **0.704237** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model thudm_cogvideox_2b
```
