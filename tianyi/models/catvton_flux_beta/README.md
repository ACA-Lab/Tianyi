# xiaozaa/catvton-flux-beta

The try-on model takes a person image, the corresponding agnostic mask and a garment from a different person. It scores the clothed-person crop returned by the author’s beta pipeline. The BF16 FLUX.1-Fill-dev pipeline supplies the text encoders and VAE. The model’s transformer is loaded from the configured checkpoint. The original author function runs on CUDA with guidance 30 and 30 steps, composes a 1152 × 768 canvas and splits it into two 576 × 768 images. The gated base requires accepted Hugging Face access and a logged-in local cache. [Model](https://huggingface.co/xiaozaa/catvton-flux-beta/tree/4088ab884c686e07396d1eb12cf10bf0facb65e0) · [Base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a) · [Author inference function](https://github.com/nftblackmagic/catvton-flux/blob/59dd165375c94313838c928cae0a9c22a6a25e90/tryon_inference.py)

Example inputs · [avatar-person.jpg](avatar-person.jpg) · [avatar-garment-mask.png](avatar-garment-mask.png) · [example-shirt.png](example-shirt.png)

```sh
bash tianyi/models/catvton_flux_beta/run.sh \
  --image /workspace/tianyi/models/catvton_flux_beta/avatar-person.jpg \
          /workspace/tianyi/models/catvton_flux_beta/avatar-garment-mask.png \
          /workspace/tianyi/models/catvton_flux_beta/example-shirt.png \
  --prompt 'Put the shirt on the person.' \
  --seed 42 --output /outputs/result.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```sh
python3 -m evaluation.viton_hd_edit.evaluate --model catvton_flux_beta
```

Run `M002272-edit-03` scored 50 inputs on one NVIDIA A100 under the model-specific ImgEdit Judge rubric. The mean was **3.05/5 (0.610)**. The reported mean includes 4 responses that violated the dimension-order instruction. [VITON-HD evaluation](../../../evaluation/viton_hd_edit/README.md)
