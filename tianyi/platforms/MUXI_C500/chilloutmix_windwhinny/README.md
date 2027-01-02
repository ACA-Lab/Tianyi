# ChilloutMix (windwhinny) on MetaX C500

[windwhinny's ChilloutMix](https://huggingface.co/windwhinny/chilloutmix/tree/e0bf5daebbfb76e757baaf4ce88e0c1cc4df7525)
is a Stable Diffusion text-to-image model. The C500 launcher uses the
[A100 loader](../../../models/chilloutmix_windwhinny/infer.py) and
[settings](../../../models/chilloutmix_windwhinny/config.json). The text
encoder, UNet and VAE run in FP16. Generation uses 50 PNDM steps, guidance
7.5 and a CPU generator for a 512 × 512 image.

## Inference

Follow the [C500 setup](../README.md#setup) and run from
the repository root. The first run fetches the pinned Diffusers files
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/chilloutmix_windwhinny/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/chilloutmix_windwhinny/bench.png
```

C500 uses fixed FP16 blocks in the time embeddings, attention outputs and
the feed-forward layer in the middle of the UNet.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with CPU seeds 42–141 and scores the generated images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chilloutmix_windwhinny
```
