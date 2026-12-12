# BitDance-14B-16x on MetaX C500

BitDance-14B-16x (M001849) generates 16 image tokens at a time with a binary diffusion sampler. The [shared pipeline](../../../models/bitdance_14b_16x/README.md) runs the vision head and decoder on the first C500 and the language model and projector on the second. Both platforms use BF16 autocast, 50 sampling steps, guidance 7.5 and 1024 × 1024 output.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICES` to your two allocated render nodes. The launcher downloads the [publisher’s weights](https://huggingface.co/shallowdream204/BitDance-14B-16x/tree/eb7ba3ca19756c55c2d4ad0054cd50ba8cfadb54) on first use.

```sh
export MUXI_RENDER_DEVICES=/dev/dri/renderD134,/dev/dri/renderD135
bash tianyi/platforms/MUXI_C500/bitdance_14b_16x/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the first 100 prompts with seeds 42–141. C500 scored **0.99375** and A100 scored **0.975**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bitdance_14b_16x
```
