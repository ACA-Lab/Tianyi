# DeepGen 1.0 image editing on MetaX C500

DeepGen edits an RGB image from a text instruction. It uses the
[author’s Diffusers weights](https://huggingface.co/deepgenteam/DeepGen-1.0-diffusers/tree/85c2ed257b9406d8531965c68e140dc7fdb81382)
and the [A100 sampling settings](../../../models/deepgen_image_edit/config.json).
Each edit uses BF16, 50 FlowMatch Euler steps and guidance 4 at 512 × 512.

## Inference

Follow the [C500 setup](../README.md#setup) and put the shared
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) and your photo
in `outputs/`. The runner downloads the model from Hugging Face.

Example input · [castle.jpg](../../../models/deepgen_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/deepgen_image_edit/run.sh \
  --image /workspace/tianyi/models/deepgen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/bicycle.png
```

The seed controls the initial denoising noise. The VAE samples the source
image separately, so repeated edits can differ.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) downloads 50 fixed examples
and the Judge from [Hugging Face](https://huggingface.co/datasets/sysuyy/ImgEdit).
It generates one edit per instruction and averages three ratings per edit.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model deepgen_image_edit
```
