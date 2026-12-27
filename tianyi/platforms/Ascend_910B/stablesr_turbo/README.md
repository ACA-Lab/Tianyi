# StableSR Turbo on Ascend 910B

Restore a 512 × 512 crop in four steps. The runner downloads the [Turbo and CFW checkpoints](https://huggingface.co/Iceclear/StableSR). The [author's license](https://github.com/IceClear/StableSR/blob/398ee9383777e255540ea027a704c8ce1f32145b/LICENSE.txt) limits use to non-commercial purposes.

```sh
bash tianyi/platforms/Ascend_910B/stablesr_turbo/run.sh \
  --image /workspace/tianyi/models/stablesr_turbo/bench-128.png --seed 42 --output /outputs/restored.png
```

[ImgEdit](../../../../evaluation/imgedit/) scores 50 images. Only the judge sees the editing instructions.

```sh
python3 -m evaluation.imgedit.evaluate_ascend910b --model stablesr_turbo
```
