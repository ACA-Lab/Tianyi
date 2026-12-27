# Qualcomm Stable Diffusion 1.5 on Ascend 910B

Generate a 512 × 512 image with the [ModelScope checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [A100 settings](../../../models/qai_sd15_cuda/config.json).

```bash
bash tianyi/platforms/Ascend_910B/qai_sd15_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qai_sd15_cuda/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qai_sd15_cuda
```
