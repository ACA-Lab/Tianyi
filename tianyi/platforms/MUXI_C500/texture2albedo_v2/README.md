# Texture2Albedo v2 on MetaX C500

Texture2Albedo v2 edits a texture to show its base color without lighting or reflections. The runner uses the author's custom-prompt route. It resizes the RGB image to 1024 × 1024, samples in BF16 with four steps, guidance 1 and a CPU seed, and resizes the result to the original dimensions. The first run downloads the pinned Klein base and albedo adapter. [Klein weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) · [Albedo adapter](https://huggingface.co/paom/texture2albedo-v2/tree/49ecbbf34468ebe2c943eeaec24b4f14c62f2d49)

## Inference

Build the shared image, set `MUXI_RENDER_DEVICE` to your C500 render node, and provide `HF_TOKEN` with read access to the model. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [warm-studio.jpg](../../../models/texture2albedo_v2/warm-studio.jpg)

```sh
bash tianyi/platforms/MUXI_C500/texture2albedo_v2/run.sh \
  --image /workspace/tianyi/models/texture2albedo_v2/warm-studio.jpg \
  --prompt 'Remove shadows and recover the surface colors.' \
  --seed 42 --output /outputs/albedo.png
```

## Evaluation

The original ImgEdit Judge scored the 50 C500 outputs **0.766** and the A100 outputs **0.768**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model texture2albedo_v2 --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model texture2albedo_v2 --phase generate
```

Share or copy `outputs/texture2albedo_v2/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model texture2albedo_v2 --phase score --a100-judge
```
