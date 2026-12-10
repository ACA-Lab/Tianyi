# StableSR Turbo

The author sampler restores images at 512 × 512 with four DDPM steps, a CFW decoder weight of 0.5 and wavelet color correction. The launcher downloads the Turbo and CFW checkpoints from Hugging Face and runs on one A100. The author code is licensed for non-commercial use. [StableSR source and license](https://github.com/IceClear/StableSR/tree/398ee9383777e255540ea027a704c8ce1f32145b) · [Checkpoints](https://huggingface.co/Iceclear/StableSR/tree/932e2863fb9f40f111d1c03c160a5fc94921cb62)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/stablesr_turbo/run.sh --image /workspace/tianyi/models/stablesr_turbo/bench-128.png --seed 42 --output /outputs/restored.png
python3 evaluation/imgedit/evaluate.py --model stablesr_turbo
```

The archived ImgEdit score was **0.476** (2.38/5) across 50 inputs. StableSR receives only the source image and seed. ImgEdit Judge uses the original instructions to score the outputs. [Evaluation](../../../evaluation/imgedit/README.md)
