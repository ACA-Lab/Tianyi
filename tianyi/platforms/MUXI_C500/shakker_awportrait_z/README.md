# AWPortrait-Z on MetaX C500

AWPortrait-Z is a LoRA for generating portraits from text with Z-Image-Turbo. The runner downloads the pinned base and LoRA on first use. It loads both in BF16 and generates 512 × 512 images with nine FlowMatch Euler steps, guidance 0, and a CPU seed. [Z-Image-Turbo weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [AWPortrait-Z weights](https://huggingface.co/Shakker-Labs/AWPortrait-Z/tree/9f264c4784cf3a9be4ba4769b9bb516d84905365)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/shakker_awportrait_z/run.sh \
  --prompt "Portrait of a traveler in a blue coat, morning light" \
  --seed 42 --output /outputs/awportrait-z.png
```

## Evaluation

The evaluator generates images from the 100 GenEval prompts and scores object presence and counts. Both C500 and A100 scored **0.91875**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_z
```
