# LTX-2.3 Transition LoRA on MetaX C500

Transition LoRA adapts LTX-2.3 for video transitions. This workflow uses
LTX-2.3 Dev with the distilled LoRA at strength 0.5 and the transition LoRA at
strength 1. It generates 25 frames with audio at 576 × 320 and 24 fps using
eight Euler ancestral CFG++ steps and CFG 4.

With the shared C500 image and an allocated render node, run from the repository root.

```sh
tianyi/platforms/MUXI_C500/ltx23_transition_lora/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_transition_lora/sample.mp4
```

The launcher downloads the published weights on first use. [Transition adapter](https://huggingface.co/joyfox/LTX-2.3-Transition-LORA/tree/685118b10fdc2aea63b47bbc6c395fe8c602db53) · [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) · [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_transition_lora
```

The 16-dimension VBench proxy uses the same 15 text prompts and seeds as A100.
The prompts are passed verbatim. [Evaluation](../../../../evaluation/vbench_t2v/README.md)
