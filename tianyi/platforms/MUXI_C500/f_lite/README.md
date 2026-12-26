# F-Lite on MetaX C500

[Freepik and fal's F-Lite](https://huggingface.co/Freepik/F-Lite) is a
text-to-image diffusion transformer. The runner uses the [A100 loader and
settings](../../../models/f_lite/config.json) with FP16 weights, CPU offload,
VAE tiling and slicing. Each 512 × 512 image takes 50 steps with guidance 7.5.

## Inference

Use the [shared image](../whitebox_cartoonizer/README.md#inference) on a host
with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the assigned render
node. The first transformer block uses the same reciprocal square root
rounding table as CTM. If you already have `outputs/ctm/rsqrt.raw`, skip
the A100 command.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.f_lite.capture
```

Run from the repository root on C500. The first run downloads the weights
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/f_lite/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#f-lite-on-c500) runs the
first 100 prompts with a CPU generator seeded from 42 through 141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model f_lite
```
