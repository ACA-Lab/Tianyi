# FLUX.1 Lumière Alpha on MLU590

[Lumière Alpha](https://huggingface.co/aixonlab/flux.1-lumiere-alpha/tree/11735b8d6804fd12da2d1f3cb40e94ada5148709)
is a FLUX.1-dev fine-tune for realistic images. This preset follows the
[author's ComfyUI example](https://huggingface.co/aixonlab/flux.1-lumiere-alpha/blob/11735b8d6804fd12da2d1f3cb40e94ada5148709/comfy/lumiere_alpha_workflow.json)
with 30 Euler steps, a beta schedule and guidance 3 at 1408 × 1408.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads the FP8 checkpoint, CLIP-L and the Q6_K T5
encoder from Hugging Face and the FLUX.1-dev VAE from ModelScope.
The loader converts FP8 weights to BF16 on the CPU. Denoising runs on MLU590.

```sh
bash tianyi/platforms/MLU_590/flux_lumiere_alpha_beta/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [workflow](../../../models/flux_lumiere_alpha_beta/workflow.json) passes your prompt straight to the text encoders.
It runs the transformer and VAE in BF16.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_lumiere_alpha_beta
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages single-object and two-object accuracy.
