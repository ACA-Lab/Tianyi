# SomethingV2.2 on MetaX C500

[SomethingV2.2](https://huggingface.co/NoCrypt/SomethingV2_2/tree/e3f7b49fdc4d9d0320babb464c8b1deea8e39dde) is an anime illustration model based on Stable Diffusion 1.5.

## Inference

Follow the [C500 setup](../README.md#setup).
The first run downloads the model and the [EasyNegative embedding](https://huggingface.co/datasets/gsdf/EasyNegative) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/something_v2_2/run.sh \
  --prompt 'a mountain village at sunrise' --seed 42 --output /outputs/example.png
```

DPM++ 2M Karras runs for 20 steps at 456 × 592 with guidance 7.
The second pass enlarges the latent by 1.65 and refines it for 12 steps
at strength 0.53. The final image measures 752 × 976 pixels.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100
prompts with CPU seeds 42–141. The CPU detector reports the mean of the
single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model something_v2_2
```
