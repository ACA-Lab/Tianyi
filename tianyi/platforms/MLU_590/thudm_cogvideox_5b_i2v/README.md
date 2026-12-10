# THUDM CogVideoX-5B I2V on MLU590

CogVideoX-5B I2V animates an input image using a text prompt. The BF16 checkpoint stays on one MLU590 with VAE slicing enabled. It generates 49 frames at 720 × 480 with 50 DDIM steps and guidance 6, then encodes H.264 at 8 FPS. [Checkpoint](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11) · [Settings](../../../models/thudm_cogvideox_5b_i2v/config.json)

```bash
bash tianyi/platforms/MLU_590/thudm_cogvideox_5b_i2v/run.sh --image /outputs/input.jpg --prompt 'A dog turns toward the camera' --seed 42 --output /outputs/thudm_cogvideox_5b_i2v/dog.mp4
```

The official 15-image VBench I2V subset scored **0.871248** on MLU590 and **0.868970** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model thudm_cogvideox_5b_i2v
```
