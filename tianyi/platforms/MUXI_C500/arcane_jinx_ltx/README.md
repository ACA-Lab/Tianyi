# Arcane Jinx LTX 2.3 on MetaX C500

[Arcane Jinx](https://huggingface.co/Cseti/LTX2.3-22B_Arcane-Jinx_v1)
is a LoRA for LTX 2.3 text-to-video generation. The runner downloads
the weights from Hugging Face and uses the [A100 workflow](../../../models/arcane_jinx_ltx/workflow.json).
It adds `Nfj1nx` to the prompt and sets the character and distilled
LoRA strengths to 0.8 and 0.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/arcane_jinx_ltx/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/sample.mp4
```

The sampler runs eight Euler ancestral CFG++ steps with CFG 4.
The output contains 33 frames at 576 × 320 and 24 fps.

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 fixed
prompts with seeds 42–56. The final score averages 16 dimensions equally.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model arcane_jinx_ltx
```
