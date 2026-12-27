# HimawariMix v8 on Ascend 910B

The runner downloads the [Hugging Face checkpoint](https://huggingface.co/natsusakiyomi/HimawariMixs) and [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and generates a 512 × 512 image with the [A100 settings](../../../models/himawari_mix_v8/config.json).

```bash
bash tianyi/platforms/Ascend_910B/himawari_mix_v8/run.sh --prompt 'Sunflowers on a windowsill' --seed 42 --output /outputs/himawari_mix_v8.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model himawari_mix_v8
```
