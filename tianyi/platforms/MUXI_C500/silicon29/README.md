# Silicon29 on MetaX C500

[Silicon29](https://huggingface.co/Xynon/SD-Silicon/tree/248976c6a1b70526b9faebaa197ee04104bc56ef) is a Stable Diffusion 1.5 checkpoint for text-to-image generation.

## Inference

Follow the [C500 setup](../README.md#setup).
The first run downloads the checkpoint and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/silicon29/run.sh \
  --prompt 'a seaside town in winter' --seed 42 --output /outputs/example.png
```

DPM++ 2M uses guidance 13 and 42 steps at 512 × 512.
The second pass doubles the latent resolution and runs another 42 steps
at strength 0.5 to produce a 1024 × 1024 image.

The UNet uses native FP16 convolutions. At 1024 × 1024, attention runs in
blocks of 2,048 queries. Each block uses all keys and values.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100
prompts with CPU seeds 42–141. The CPU detector reports the mean of the
single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model silicon29
```
