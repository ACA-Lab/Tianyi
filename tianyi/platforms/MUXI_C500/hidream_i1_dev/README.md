# HiDream-I1-Dev on MetaX C500

[HiDream-I1-Dev](https://modelscope.cn/models/HiDream-ai/HiDream-I1-Dev)
generates a 1024 × 1024 image from a prompt. The [A100 pipeline](../../../models/hidream_i1_dev/)
splits the transformer across two cards and runs the four text encoders
on a third. It uses BF16, 28 FlowMatch LCM steps, shift 6 and guidance 0.

## Inference

Build the [shared C500 image](../../../../dockerfiles/README.md) and set
`MUXI_RENDER_DEVICES` to the three allocated render nodes, separated by commas.
Accept the [Llama 3.1 8B Instruct license](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
and set `HF_TOKEN` for the first download. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/hidream_i1_dev/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_i1_dev/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 and scores the images on the first card.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_i1_dev
```
