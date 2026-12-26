# xiaozaa/cat-tryoff-flux

The extraction model takes a person image and its agnostic mask. It saves the cropped garment for scoring and the author’s second output as a supplemental image. The BF16 FLUX.1-Fill-dev pipeline supplies the text encoders and VAE. The model’s transformer is loaded from the configured checkpoint. The original author function runs on CUDA with guidance 30 and 50 steps, composes a 1152 × 768 canvas and splits it into two 576 × 768 images. The gated base requires accepted Hugging Face access and a logged-in local cache. [Model](https://huggingface.co/xiaozaa/cat-tryoff-flux/tree/476deea0f77173fa4644ecf52fdbe28c46945f13) · [Base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a) · [Author inference function](https://github.com/nftblackmagic/catvton-flux/blob/59dd165375c94313838c928cae0a9c22a6a25e90/tryoff_inference.py)

Example inputs · [avatar-person.jpg](avatar-person.jpg) · [avatar-garment-mask.png](avatar-garment-mask.png)

```sh
bash tianyi/models/cat_tryoff_flux/run.sh \
  --image /workspace/tianyi/models/cat_tryoff_flux/avatar-person.jpg \
          /workspace/tianyi/models/cat_tryoff_flux/avatar-garment-mask.png \
  --prompt 'Show the shirt on a plain background.' \
  --seed 42 --output /outputs/result.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```sh
python3 -m evaluation.viton_hd_edit.evaluate --model cat_tryoff_flux
```

Run `M002271-edit-04` scored 50 inputs on one NVIDIA A100 under the model-specific ImgEdit Judge rubric. The mean was **4.84/5 (0.968)**. The reported mean includes 1 response that violated the dimension-order instruction. [VITON-HD evaluation](../../../evaluation/viton_hd_edit/README.md)
