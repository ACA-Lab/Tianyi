# SakuraMix v4 on Ascend 910B

The runner downloads the [Hugging Face checkpoint](https://huggingface.co/natsusakiyomi/SakuraMix) and [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5). It generates a 512 × 512 image with the [A100 settings](../../../models/sakura_mix_v4/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sakura_mix_v4/run.sh --prompt 'Sunflowers on a windowsill' --seed 42 --output /outputs/sakura_mix_v4.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sakura_mix_v4
```
