# Ideogram 4 Unconditional LoRA on MetaX C500

The [rank-16 adapter](https://huggingface.co/ostris/ideogram_4_unconditional_lora)
changes the negative prediction used for classifier-free guidance.
The [A100 setup](../../../models/ideogram_4_unconditional_lora/infer.py)
copies the positive transformer into the negative branch and applies the
adapter to 211 layers there. The native logit-normal schedule runs 50 steps
at guidance 7.5 for a 512 × 512 image.

## Inference

Accept the [Ideogram 4 FP8 terms](https://huggingface.co/ideogram-ai/ideogram-4-fp8)
and set `HF_TOKEN` for the weight download. Use the
[shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. Place the
[shared A100 sampling table](../pyramid_flow_sd3/README.md#inference)
in `outputs/a100-trig.npz`.

```sh
bash tianyi/platforms/MUXI_C500/ideogram_4_unconditional_lora/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The native caption verifier warns about plain text. The sampler uses the
prompt as supplied.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with seeds 42–141. It reports the mean of the two category
accuracies for single objects and pairs of objects.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_unconditional_lora
```
