# 7th Heaven Izumi Abyssdiff on MetaX C500

[7th Heaven Izumi Abyssdiff](https://huggingface.co/jkgirl/7thHeaven_Izumi_abyssdiff/tree/082f181d241b544ba9c35d80d573dbd107586f5e)
is a Stable Diffusion text-to-image model. The C500 runner uses the
[A100 pipeline](../../../models/seventh_heaven_izumi_abyssdiff/infer.py) to
generate 512 × 512 images in FP16 with 50 DDIM steps, guidance 7.5 and an
empty negative prompt. Both platforms draw the initial noise on CPU.

## Inference

Follow the [MetaX C500 setup](../whitebox_cartoonizer/README.md) and run from
the repository root. The first run downloads the checkpoint, the Stable
Diffusion v1.5 configuration and the
[CLIP text encoder and tokenizer](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)
from Hugging Face. The [shared configuration](../../../models/seventh_heaven_izumi_abyssdiff/config.json)
pins all three revisions.

```sh
bash tianyi/platforms/MUXI_C500/seventh_heaven_izumi_abyssdiff/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/seventh_heaven_izumi_abyssdiff/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seventh_heaven_izumi_abyssdiff
```
