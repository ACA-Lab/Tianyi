# FLUX.1 Dev Dedistilled Mix Tuned FP8 on MetaX C500

This FLUX.1 Dev variant generates 768 × 768 images in eight Euler steps with the simple schedule and FLUX guidance 3.5. Both platforms use the same ComfyUI graph and CPU seed. ComfyUI loads the transformer from FP8 weights for BF16 computation and decodes in BF16. The first run downloads the checkpoint, text encoders and VAE. [Checkpoint](https://huggingface.co/wikeeyang/Flux.1-Dedistilled-Mix-Tuned-fp8/tree/aa921713d364c8e460fbb356601d5e011fea7979) · [Text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) · [VAE](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/flux_dev_dedistilled_mix_fp8/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev_dedistilled_mix_fp8
```

Scoring the original BF16 outputs with the same GenEval evaluator yielded **0.8625** on C500 and **0.8875** on A100 across 100 prompts. [GenEval dataset and scoring](../../../../evaluation/geneval/README.md)
