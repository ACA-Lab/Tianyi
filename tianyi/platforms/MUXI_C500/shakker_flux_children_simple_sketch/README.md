# Shakker FLUX Children Simple Sketch on MetaX C500

[Children Simple Sketch](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Children-Simple-Sketch)
adds a hand-drawn illustration style to FLUX.1-dev. The launcher adds
`sketched style,` to each prompt.

## Inference

Use the [shared C500 image](../README.md#setup)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_children_simple_sketch/run.sh \
  --prompt 'a sailboat on a lake' --seed 42 \
  --output /outputs/shakker_flux_children_simple_sketch/sailboat.png
```

Following the [author's example](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Children-Simple-Sketch#inference),
the pipeline fuses the adapter at strength 1.5 on CPU in BF16 before
moving to C500. It uses 24 FlowMatch Euler steps and guidance 3.5 at
1024 × 1024.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 553 prompts with
CPU seeds 42–594. Only the generation prompt receives the style prefix.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_children_simple_sketch --full
```

Images and scores go to `outputs/shakker_flux_children_simple_sketch/geneval553_muxic500/`.
Add `--score-only` to score an existing run.

For the 553-image comparison, use the same BF16 configuration on A100
and score both sets with the A100 detector. See the [paired GenEval commands](../../../../evaluation/geneval/README.md#shakker-flux-children-simple-sketch-on-metax-c500).
