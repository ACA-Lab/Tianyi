# Nunchaku FLUX.1 Kontext on MetaX C500

[Nunchaku FLUX.1 Kontext](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-kontext-dev)
uses an INT4 transformer to edit a photo from a text instruction.
The pipeline chooses the output dimensions from the RGB source image.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the transformer from Hugging Face
and the [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope.

Example input · [castle.jpg](../../../models/nunchaku_flux_kontext/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_flux_kontext/run.sh \
  --image /workspace/tianyi/models/nunchaku_flux_kontext/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/nunchaku_flux_kontext/config.json)
sets 28 steps, guidance 2.5 and a 512-token limit. The text encoders and
VAE use BF16.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 editing instructions with
device seeds 42–91. ImgEdit Judge compares each result with the source
image and the instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_flux_kontext
```
