# InstantIR on MLU590

InstantIR restores degraded images with an SDXL base, a DINOv2 image encoder,
and the author's adapter, previewer and aggregator. It runs 30 FP16 denoising
steps with guidance 7 and the DDPM scheduler. The previewer uses the LCM
single-step scheduler. The launcher downloads the pinned weights from
Hugging Face and ModelScope.
[Author source](https://github.com/instantX-research/InstantIR/tree/183ccf559446f472e4a10a276f0ecf908df4adb7)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [bench-blurred.png](../../../models/instantir/bench-blurred.png)

```bash
tianyi/platforms/MLU_590/instantir/run.sh \
  --image /workspace/tianyi/models/instantir/bench-blurred.png \
  --prompt 'Restore the photo and recover natural details.' \
  --seed 42 --output /outputs/restored.png
```

ImgEdit downloads the 50 source images and scores each restored output.
[ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model instantir
```
