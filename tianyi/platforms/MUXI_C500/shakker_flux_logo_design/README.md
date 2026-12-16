# Shakker FLUX Logo Design on MetaX C500

[Logo Design](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Logo-Design)
is a FLUX.1-dev LoRA for generating logos from text. The
[A100 loader](../../../models/flux_lora_fp16.py) downloads the
[base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_logo_design/run.sh \
  --prompt "A simple blue heron logo on white" --seed 42 --output /outputs/heron.png
```

The FP16 pipeline uses 1024 × 1024 pixels, 28 FlowMatch Euler steps,
guidance 3.5 and a CPU generator. C500 rounds the T5 input projections
to FP16 after each 1,024-channel block and computes the VAE decoder's last
group normalization in FP32 to avoid variance overflow.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts
with seeds 42–141. Both platforms scored **0.8125**, with 74/80 single-object
and 14/20 two-object images accepted.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_logo_design
```
