# SD3.5 Linear Red Light on MLU590

Linear Red Light is a LoRA for adding red light streaks to images generated
by Stable Diffusion 3.5 Large. Diffusers runs the active component on the
MLU in BF16 and keeps idle components in host memory.

## Inference

Run from the repository root. The first run downloads the
[base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)
from ModelScope and the [LoRA](https://huggingface.co/Shakker-Labs/SD3.5-LoRA-Linear-Red-Light/tree/5cacdb5abf2413af10d7cc3fe4de0c904faa2286)
from Hugging Face. Both platforms use the [same configuration](../../../models/sd35_linear_red_light/config.json)
for 768 × 768 images, 24 FlowMatch Euler steps, guidance 4 and the negative
prompt. The MLU run approximates CUDA's initial noise with Philox on the CPU.

```bash
bash tianyi/platforms/MLU_590/sd35_linear_red_light/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_linear_red_light/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_linear_red_light
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer gives equal weight to the single-object and
two-object groups. MLU590 scored **0.90000** and A100 **0.86875**.
