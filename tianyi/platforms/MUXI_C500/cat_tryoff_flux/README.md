# CAT-Tryoff-Flux on MetaX C500

CAT-Tryoff-Flux reconstructs the front of a garment from a photograph of a
person wearing it and a matching agnostic mask. The [author’s function](https://github.com/nftblackmagic/catvton-flux/blob/59dd165375c94313838c928cae0a9c22a6a25e90/tryoff_inference.py)
uses the [A100 settings](../../../models/cat_tryoff_flux/config.json) with
BF16 weights, 50 steps and guidance 30.

## Inference

Build the [shared C500 image](../../../../dockerfiles/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated render node. Accept the
[FLUX.1 Fill terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)
and set `HF_TOKEN` with read access. The first run downloads the base model
and the [CAT-Tryoff-Flux transformer](https://huggingface.co/xiaozaa/cat-tryoff-flux/tree/476deea0f77173fa4644ecf52fdbe28c46945f13).

Pass the person image first and the mask second. The 1152 × 768 result is
split into two 576 × 768 images. The left half is saved as `garment.png`
and the right half as `supplemental/garment.png`.

Example inputs · [avatar-person.jpg](../../../models/cat_tryoff_flux/avatar-person.jpg) · [avatar-garment-mask.png](../../../models/cat_tryoff_flux/avatar-garment-mask.png)

```sh
bash tianyi/platforms/MUXI_C500/cat_tryoff_flux/run.sh \
  --image /workspace/tianyi/models/cat_tryoff_flux/avatar-person.jpg \
          /workspace/tianyi/models/cat_tryoff_flux/avatar-garment-mask.png \
  --seed 42 --output /outputs/garment.png
```

## Evaluation

The [VITON-HD evaluation](../../../../evaluation/viton_hd_edit/README.md)
uses 50 person and mask pairs with seeds 42–91. ImgEdit Judge scores the
extracted garment against both inputs.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model cat_tryoff_flux
```
