# FLUX Renoir on MetaX C500

[FLUX Renoir](https://huggingface.co/openfree/pierre-auguste-renoir/tree/6ee541bec52ca5bf1bbbe00c962523fdf5c3182c) is a LoRA for FLUX.1-dev that renders portraits and landscapes in an impressionist style.
The runner appends `Renoir` to each prompt.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_pierre_auguste_renoir/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The BF16 pipeline uses 28 FlowMatch Euler steps at 1024 × 1024, guidance 3.5,
a 512-token limit and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_pierre_auguste_renoir
```
