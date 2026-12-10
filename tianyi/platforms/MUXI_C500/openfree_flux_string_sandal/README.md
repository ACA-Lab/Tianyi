# FLUX String Sandal LoRA on MetaX C500

String Sandal is a text-to-image LoRA for generating string sandal designs.
Both platforms use the same BF16 FLUX.1-dev base, LoRA and scheduler. Inference
uses 20 steps, a guidance scale of 3.5, a 256-token text limit and 512 × 512
images. [LoRA weights](https://huggingface.co/openfree/string-sandal/tree/520ee84da2e1a23081510c6ceeeb5adafaba8dfe) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

Build the shared C500 image and select the allocated render node. The launcher
fetches the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_string_sandal/run.sh \
  --prompt 'a product photo of handcrafted string sandals' --seed 42 \
  --output /outputs/string-sandal.png
```

## Evaluation

Both platforms use the first 100 GenEval prompts and seeds 42 through 141.
Mean category accuracy was **0.80000** in the C500 retest and **0.80625** on A100.
[GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_string_sandal
```
