# LTX-2.3 Uncompress on MLU590

The [Uncompress adapter](https://huggingface.co/oumoumad/LTX-2.3-22b-IC-LoRA-Uncompress/tree/a82db9878336f2501135f30f7585bf3e7dbe596d) reduces blocking and ringing in compressed video. The ComfyUI graph uses the LTX-2.3 22B dev checkpoint, 50 Euler steps, CFG 4, and tiled VAE decoding. The runner downloads the model weights from their pinned Hugging Face revisions.

## Inference

Place 17 ordered 576 × 320 RGB PNG frames from a 24 fps clip in `$PWD/outputs/guides`.

```bash
tianyi/platforms/MLU_590/ltx23_uncompress/run.sh \
    --frames /outputs/guides --seed 42 --output /outputs/restored.mp4
```

## Evaluation

```bash
python3 evaluation/davis_video_restoration/evaluate_MLU590.py --model ltx23_uncompress
```

The evaluator downloads the DAVIS 2017 validation frames, prepares five H.264 CRF 44 inputs, and reports RGB PSNR, SSIM, and LPIPS-Alex.
