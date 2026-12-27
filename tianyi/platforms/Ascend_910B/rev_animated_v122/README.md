# ReV Animated v1.2.2 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/s6yx/ReV_Animated), [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [A100 settings](../../../models/rev_animated_v122/config.json).

```bash
bash tianyi/platforms/Ascend_910B/rev_animated_v122/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rev_animated_v122/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model rev_animated_v122
```
