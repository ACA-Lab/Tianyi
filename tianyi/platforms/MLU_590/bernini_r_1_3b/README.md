# Bernini-R 1.3B on MLU590

Bernini-R 1.3B generates video from text. This workflow pairs the BF16 denoiser with a Q5_K_M UMT5 encoder and the Wan 2.1 VAE. It uses the native Bernini-R guider and 30 Euler steps with the simple schedule. Each clip has 33 frames at 832 × 480 and 16 fps. The runner converts ComfyUI's animated WebP to an H.264 MP4. [Weights](https://huggingface.co/neuregex/Bernini-1.3B-ComfyUI/tree/a34c3f96f60566e47b8729712ac92a29f87955b1) · [Guider](https://github.com/neuregex/ComfyUI-BerniniR/tree/1bd2745ad0a5bc0f1e3e17fe12f6dfcdb1a8366a)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/swimming.mp4`.

```sh
bash tianyi/platforms/MLU_590/bernini_r_1_3b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The evaluator generates one video for each of the 15 VBench prompts and averages the 16 dimension scores. The aesthetic quality, background consistency, and appearance style judges use FP16 CLIP on MLU590. The other judges run on CPU in the same image. The archived MLU590 score was **0.688653**. [VBench fixtures and judge weights](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_1_3b
```

Find the clips under `outputs/bernini_r_1_3b/vbench-t2v15-mlu590/videos/` and the scores in `vbench_metrics.json` in the parent directory.
