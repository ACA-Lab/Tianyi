# FLUX Sketch Smudge on MetaX C500

The [FLUX Sketch Smudge LoRA](https://huggingface.co/strangerzonehf/Flux-Sketch-Smudge-LoRA)
gives FLUX.1-dev images soft pencil lines and smudged shading. It uses BF16 at 1280 × 832
with 30 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_sketch_smudge/run.sh \
  --prompt 'a red bicycle leaning against a brick wall' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_sketch_smudge
```
