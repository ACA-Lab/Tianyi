# Epic Diffusion on MLU590

[Epic Diffusion](https://huggingface.co/johnslegers/epic-diffusion/tree/1e092ea9beb780df1f504ddde34fe78a13cb0fb9)
is a Stable Diffusion model for photographic and illustrated scenes.
The runner uses the scheduler bundled with the Diffusers checkpoint.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/epic_diffusion/config.json) sets
512 × 512 output, 50 DPM++ 2M steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/epic_diffusion/run.sh \
    --prompt 'a silver teapot by a window, soft morning light, photograph' \
    --seed 42 --output /outputs/teapot.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model epic_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
