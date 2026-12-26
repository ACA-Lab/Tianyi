# Apple SD 2 Base on Ascend 910B

Generate a 512 × 512 image with the [ModelScope checkpoint](https://modelscope.cn/models/stabilityai/stable-diffusion-2-base) and [A100 settings](../../../models/apple_sd2_base_cuda/config.json).

```bash
bash tianyi/platforms/Ascend_910B/apple_sd2_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/apple_sd2_base_cuda/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model apple_sd2_base_cuda
```
