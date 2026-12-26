# LTX-2.3 DeArchive on MLU590

The [DeArchive adapter][model] restores color and detail in archival-style
footage. It uses LTX-2.3 22B BF16, 50 Euler steps at CFG 4, and a tiled VAE
on MLU590. The input is 17 ordered RGB PNG frames at 576 × 320 and the
output is a 24 fps MP4. The runner downloads the pinned weights from
Hugging Face.

Example input · [archive-frames](../../../models/ltx23_dearchive/archive-frames/)

```sh
bash tianyi/platforms/MLU_590/ltx23_dearchive/run.sh \
  --frames /workspace/tianyi/models/ltx23_dearchive/archive-frames \
  --output /outputs/restored.mp4
```

The evaluator downloads DAVIS 2017, applies the synthetic archival
degradation to five fixed clips, and reports RGB PSNR and SSIM.

```sh
python3 evaluation/davis_video_restoration/evaluate_MLU590.py --model ltx23_dearchive
```

[model]: https://huggingface.co/oumoumad/ltx-2.3-dearchive-lora/tree/c106f0fa10519cb9cbb5aedaea2a4c562790c9f2
