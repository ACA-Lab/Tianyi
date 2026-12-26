# GLM-Image editing on MetaX C500

GLM-Image edits an RGB image from a text instruction. The C500 runner uses the [A100 configuration](../../../models/glm_image_edit/config.json) and downloads the [BF16 checkpoint](https://huggingface.co/zai-org/GLM-Image/tree/2c433cc0cbc293bde2ac8ca9624f279b5d23fcf4) on first use. It aligns the source image with the vision encoder's token grid and produces a 1024 × 1056 image in 50 steps with guidance 1.5.

## Inference

[Build the shared image and select a C500](../whitebox_cartoonizer/README.md).

Example input · [castle.jpg](../../../models/glm_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/glm_image_edit/run.sh \
  --image /workspace/tianyi/models/glm_image_edit/castle.jpg \
  --prompt 'Replace the background with an underground station.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glm_image_edit
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/MUXI_C500.md#glm-image-on-c500) generates and scores 50 edits. The normalized Judge scores were **0.702** on C500 and **0.700** on A100 with the same source grid correction.
