# LTX-2 Camera Control Dolly Right on MLU590

The [Dolly Right LoRA](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Right/tree/0c0a2f9fd886da63f5954b220de0d6f034f4056d)
adds a rightward camera move to LTX-2 19B. It runs at scale 1.0 with 28 Euler
steps and guidance 4. The runner downloads the FP8 model, text encoder
and LoRA, then decodes a 49-frame, 512 × 320 clip at 24 fps using the CPU VAE. [Build the shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)

```sh
bash tianyi/platforms/MLU_590/ltx2_camera_dolly_right/run.sh \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/dolly.mp4
```

VBench runs the 15 frozen text prompts and reports the mean of 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx2_camera_dolly_right
```
