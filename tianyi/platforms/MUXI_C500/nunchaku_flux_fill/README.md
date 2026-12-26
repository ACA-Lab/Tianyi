# Nunchaku FLUX.1 Fill on MetaX C500

[Nunchaku FLUX.1 Fill](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-fill-dev)
edits an image using a rank-32 INT4 transformer. A full-white mask at the
source size lets the model edit the whole image. Both text encoders and
the VAE run in BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and set `HF_TOKEN` for the first download.

Example input · [castle.jpg](../../../models/nunchaku_flux_fill/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_flux_fill/run.sh \
  --image /workspace/tianyi/models/nunchaku_flux_fill/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/result.png
```

The [A100 settings](../../../models/nunchaku_flux_fill/config.json) use
50 steps, guidance 30 and a 512-token limit. The result is 1024 × 1024.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 editing instructions with
device seeds 42–91. ImgEdit Judge compares each result with the source
image and the instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_flux_fill
```
