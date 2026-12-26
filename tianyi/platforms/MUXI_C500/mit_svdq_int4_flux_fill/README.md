# MIT HAN Lab SVDQuant FLUX.1 Fill on MetaX C500

[MIT HAN Lab’s SVDQuant FLUX.1 Fill](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-fill-dev)
loads the INT4 transformer blocks and the unquantized layers from separate
files. A full-white mask makes the whole source image editable.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and set `HF_TOKEN` for the first download.

Example input · [castle.jpg](../../../models/mit_svdq_int4_flux_fill/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/mit_svdq_int4_flux_fill/run.sh \
  --image /workspace/tianyi/models/mit_svdq_int4_flux_fill/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/mit_svdq_int4_flux_fill/config.json)
sets 20 steps, guidance 30 and a 512-token limit. The model produces a
1024 × 1024 image using BF16 text encoders and VAE.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 editing instructions with
device seeds 42–91. ImgEdit Judge compares each result with the source
image and the instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model mit_svdq_int4_flux_fill
```
