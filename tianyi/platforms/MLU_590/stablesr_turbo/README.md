# StableSR Turbo on MLU590

StableSR Turbo restores a low-resolution source image. It uses the
author's 512 × 512 sampler with four DDPM steps, CFW decoder weight 0.5
and wavelet color correction. The launcher loads the same Turbo and CFW
checkpoints as the A100 entry.
[Source and license](https://github.com/IceClear/StableSR/tree/398ee9383777e255540ea027a704c8ce1f32145b)
· [Checkpoints](https://huggingface.co/Iceclear/StableSR/tree/932e2863fb9f40f111d1c03c160a5fc94921cb62)

Example input · [bench-128.png](../../../models/stablesr_turbo/bench-128.png)

```bash
bash tianyi/platforms/MLU_590/stablesr_turbo/run.sh \
  --image /workspace/tianyi/models/stablesr_turbo/bench-128.png --seed 42 \
  --output /outputs/restored.png
```

The evaluator restores the 50 fixed ImgEdit inputs. It passes the
original instructions to the ImgEdit Judge for scoring.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model stablesr_turbo
```
