# FLUX.2 Klein 4B NVFP4 on MetaX C500

[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-nvfp4)
edits an image from a text instruction. The [A100 workflow](../../../models/flux2_klein_4b_nvfp4_edit/workflow.json)
scales the input to one megapixel with nearest-exact interpolation and uses
four Euler steps at CFG 1. On C500 the VAE encoder accumulates its first
convolution in FP32 and returns BF16 features.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to the allocated card.
The launcher downloads the NVFP4 transformer and the [text encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B)
from Hugging Face.

Example input · [castle.jpg](../../../models/flux2_klein_4b_nvfp4_edit/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/flux2_klein_4b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) requests and
generate the edits on C500. Copy the complete output directory to the A100
host or use shared storage so the Judge can read both images in each pair.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_nvfp4_edit --phase prepare --output-dir outputs/klein
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_nvfp4_edit --phase generate --output-dir outputs/klein

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_nvfp4_edit --phase score --output-dir outputs/klein
```
