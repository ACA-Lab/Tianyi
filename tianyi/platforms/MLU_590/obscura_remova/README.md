# Obscura Remova on MLU590

[Obscura Remova](https://huggingface.co/WepeNerd/Obscura_Remova/tree/907f5d25e0b1d8fcc15936a064fd85b4609e7d2b) is an LTX 2.3 LoRA for removing foreground occlusions from video. The shared graph processes 97 frames at 1280 × 736 and 25 fps. It downloads the pinned LTX base, both LoRAs and the Gemma text encoder from Hugging Face.

## Inference

Place the guide video in `$PWD/outputs/source.mp4`. Accept the Hugging Face model terms and export `HF_TOKEN` before downloading.

```bash
tianyi/platforms/MLU_590/obscura_remova/run.sh --video /outputs/source.mp4 \
    --prompt 'Remove the window curtains from the foreground.' \
    --seed 42 --output /outputs/generated.mp4
```

## Evaluation

```bash
python3 evaluation/obscura_remova_demo/evaluate_MLU590.py --model obscura_remova
```

The evaluator uses the top panel of the public author demo as the guide and reports RGB PSNR against the bottom panel. MLU590 scored 27.228 dB and A100 scored 27.226 dB.
