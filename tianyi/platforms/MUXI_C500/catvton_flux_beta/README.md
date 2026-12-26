# CATVTON-FLUX beta on MetaX C500

CATVTON-FLUX beta puts a reference garment on a person using an agnostic mask to identify the editable region. The C500 runner uses the same author function and BF16 pipeline as A100. It returns a 576 × 768 try-on image using 30 denoising steps and guidance 30. The runner downloads the pinned weights on first use. [Try-on weights](https://huggingface.co/xiaozaa/catvton-flux-beta/tree/4088ab884c686e07396d1eb12cf10bf0facb65e0) · [FLUX.1 Fill base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. Accept the FLUX.1 Fill terms on Hugging Face and provide `HF_TOKEN` with read access. Pass the person, mask and garment in that order. The model uses a fixed prompt. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [avatar-person.jpg](../../../models/catvton_flux_beta/avatar-person.jpg) · [avatar-garment-mask.png](../../../models/catvton_flux_beta/avatar-garment-mask.png) · [example-shirt.png](../../../models/catvton_flux_beta/example-shirt.png)

```sh
bash tianyi/platforms/MUXI_C500/catvton_flux_beta/run.sh \
  --image /workspace/tianyi/models/catvton_flux_beta/avatar-person.jpg \
          /workspace/tianyi/models/catvton_flux_beta/avatar-garment-mask.png \
          /workspace/tianyi/models/catvton_flux_beta/example-shirt.png \
  --seed 42 --output /outputs/tryon.png
```

## Evaluation

The 50 VITON-HD cases use the same unpaired garments, Judge rubric and image processor as the A100 run. After aligning the Judge preprocessing, the C500 score was **0.626** and the A100 score was **0.610**. [VITON-HD evaluation and data terms](../../../../evaluation/viton_hd_edit/README.md)

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model catvton_flux_beta
```
