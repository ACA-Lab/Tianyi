# BizGen SPO on MetaX C500

BizGen publishes an SDXL SPO checkpoint as the base for its infographic and slide models. This entry generates images from text with the SPO checkpoint. Both platforms load the FP16 pipeline and generate 512 × 512 images with 50 Euler steps, guidance 7.5 and the same CPU seed. The first run downloads the pinned checkpoint. [Checkpoint](https://huggingface.co/PYY2001/BizGen/tree/daf08c54e880b5e503b4bc41d0d1b51b115c354f/spo)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/bizgen/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

Keep the C500 available for both image generation and GenEval scoring.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bizgen
```

C500 scored **0.86875** and A100 scored **0.84375** on the same 100 GenEval prompts. [GenEval dataset and scoring](../../../../evaluation/geneval/README.md)
