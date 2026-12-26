# Yayoi Mix v2.8 beta on Ascend 910B

The [checkpoint](https://huggingface.co/Kotajiro/yayoi_mix) and [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) load automatically. Sampling uses 40 DPM++ SDE Karras steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/yayoi_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/yayoi_mix/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model yayoi_mix
```
