# Japanese Stable Diffusion on MetaX C500

The rinna checkpoint generates images from Japanese text. Both platforms
use FP16 denoising and FP32 VAE decoding, with 50 PNDM steps, guidance 7.5,
and CPU-seeded noise at 512 × 512. Obtain access to the checkpoint on
Hugging Face and sign in before running the launcher.
[Model weights](https://huggingface.co/rinna/japanese-stable-diffusion/tree/b247dcafcb5f6c33aa9e480c113039b701ea4280)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/japanese_stable_diffusion/run.sh \
  --prompt "公園のベンチの写真" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model japanese_stable_diffusion
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) uses its
original English prompts. Both archived image sets scored **0.13125** on the
first 100 prompts with the same scorer.
