# All-In-One Pixel Model on MetaX C500

[All-In-One Pixel Model](https://huggingface.co/PublicPrompts/All-In-One-Pixel-Model/tree/b4330356edc9eaeb98571c144e8bbabe8bb15897)
generates 512 × 512 pixel art from text. It shares the [A100 configuration](../../../models/all_in_one_pixel_model/config.json)
for FP16 inference, 50 PNDM steps, guidance 7.5 and a CPU generator.

C500 accumulates CLIP residuals in FP32 and rounds the attention projections
to FP16 before adding bias. UNet GroupNorm rounds the group statistics to
FP16 and computes the affine transform in FP32.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to your C500 render node. The first run downloads the
weights from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/all_in_one_pixel_model/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. Mean category accuracy was 0.6375 on C500 and 0.6125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model all_in_one_pixel_model
```
