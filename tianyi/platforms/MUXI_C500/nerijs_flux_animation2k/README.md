# Animation2K on MetaX C500

[Animation2K](https://huggingface.co/nerijs/animation2k-flux/tree/f6e499a1b99a962979e043a26b086640d0961189) is a LoRA for FLUX.1-dev that gives images the look of early 2000s animation.
The runner sets the LoRA strength to 1.2 as recommended by the author.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/nerijs_flux_animation2k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The BF16 pipeline uses 28 FlowMatch Euler steps at 1024 × 1024, guidance 3.5,
a 512-token limit and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nerijs_flux_animation2k
```
