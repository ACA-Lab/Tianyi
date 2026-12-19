# FLUX Realism LoRA on MetaX C500

[VideoAditor's LoRA](https://huggingface.co/VideoAditor/Flux-Lora-Realism)
adds a photographic style to FLUX.1-dev. The runner shares the
[A100 configuration](../../../models/videoaditor_flux_realism/config.json)
for 512 × 512 images, two FlowMatch Euler steps, guidance 3.5 and a
256-token T5 limit. It uses BF16 and CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz` to match the initial noise. The runner downloads
FLUX.1-dev from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/videoaditor_flux_realism/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–594
for all 553 prompts and averages the six category scores.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model videoaditor_flux_realism --full
```
