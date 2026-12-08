# AWPortrait-QW on MetaX C500

AWPortrait-QW is a LoRA for generating portraits with Qwen-Image. The runner downloads both models on first use and loads the pipeline in BF16 with sequential CPU offload. It generates 1328 × 1328 images using 30 FlowMatch Euler steps, true CFG 4, and a CUDA seed. [Qwen-Image weights](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [AWPortrait-QW weights](https://huggingface.co/Shakker-Labs/AWPortrait-QW/tree/d873eedefccbe8c4b075eae60cd58e552569edf7)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/shakker_awportrait_qw/run.sh \
  --prompt "Portrait of a gardener in a sunlit greenhouse, natural skin tones" \
  --seed 42 --output /outputs/awportrait-qw.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **1.00000** and A100 scored **0.99375**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_qw
```
