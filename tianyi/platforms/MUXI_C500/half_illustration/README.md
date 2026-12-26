# Half Illustration on MetaX C500

Half Illustration is a FLUX.1-dev LoRA for stylized illustrations. C500 shares the A100 weights and sampling configuration, using BF16 with CPU offload, 512 × 512 output, 20 FlowMatch Euler steps, guidance 3.5, and a seeded CUDA generator. [Published LoRA](https://huggingface.co/davisbro/half_illustration/tree/34294fde98023082a2fe973ec2232ae776be85dd)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned LoRA from Hugging Face and the FLUX.1-dev base from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

```sh
bash tianyi/platforms/MUXI_C500/half_illustration/run.sh \
  --prompt 'an illustration of a florist arranging flowers in a sunny shop' \
  --seed 42 --output /outputs/florist.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.8500** on C500 and **0.88125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model half_illustration
```
