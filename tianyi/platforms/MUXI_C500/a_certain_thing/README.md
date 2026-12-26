# A Certain Thing on MetaX C500

[A Certain Thing](https://huggingface.co/JosephusCheung/ACertainThing) is a Stable Diffusion model for anime illustrations.
The C500 runner uses the checkpoint's 11-layer CLIP encoder and runs the
UNet and VAE in FP16.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
weights from Hugging Face. The runner generates a 512 × 512 image with
28 Euler ancestral steps, guidance 11 and a CPU generator.

```sh
bash tianyi/platforms/MUXI_C500/a_certain_thing/run.sh \
  --prompt 'an illustrated mountain railway in spring' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#a-certain-thing-on-metax-c500)
uses the first 100 prompts with seeds 42–141. The CPU scorer reports the
mean of single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certain_thing
```
