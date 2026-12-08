# AsymFLUX.2 Klein 9B on MetaX C500

AsymFLUX.2 adapts FLUX.2 Klein Base 9B to generate images in pixel space with
an Oklab color transform. Both platforms use BF16 weights, 38 denoising
steps, guidance 4.0, and a seeded CPU generator for 960 × 1280 images.
[AsymFLUX.2 adapter](https://huggingface.co/Lakonik/AsymFLUX.2-klein-9B/tree/04be923ac0c9bb5aff343a19aadb5b9de199e386) ·
[FLUX.2 Klein Base 9B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=7f8ed8ad7bf5edb595bd778bc91f3fb377134f8e)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
bash tianyi/platforms/MUXI_C500/asymflux2_klein_9b/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model asymflux2_klein_9b
```

[GenEval100](../../../../evaluation/geneval/README.md) measures single-object
and two-object accuracy on the first 100 prompts. The accepted macro-average
accuracy was **0.94375** on C500 and **0.96875** on A100.
