# MoviiGen 1.1 on MetaX C500

[MoviiGen 1.1](https://github.com/ZulutionAI/MoviiGen1.1/tree/e9d5998a4425444836a20c282ec96251c0d837c5)
generates video from text. Two C500 cards share the BF16 model using FSDP
and Ulysses. The first card encodes the prompts, with CPU support for
T5 matrix products and softmax. Each clip has 33 frames at 480 × 320 and
16 fps. Both platforms use 12 UniPC steps, shift 5 and guidance scale 5.

## Inference

[Build the shared image and select two cards](../README.md#multiple-gpus)
on a host with AVX-512. The first run downloads the
[weights](https://huggingface.co/ZuluVision/MoviiGen1.1/tree/5c6e6177ed7b86432cf499fb3c9cfa1ea1ecfcf2).

Reuse the [noise and attention tables](../ctm_lsun_bedroom/README.md#inference)
and [PhotoMaker table](../photomaker_v2/README.md#inference) in `outputs/`.
The runner reads `a100-trig.npz`, `ctm/ex2.json`, `ctm/ex2.z` and
`photomaker.npz`.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/moviigen_1_1/run.sh \
  --prompt "A person swimming in the ocean." --seed 42 --output /outputs/movii.mp4
```

## Evaluation

Keep the same GPU and asset settings. [VBench](../../../../evaluation/vbench_t2v/README.md)
uses one C500 to score the 15 clips and averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model moviigen_1_1
```
