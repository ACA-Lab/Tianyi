# FLUX.2-dev NVFP4 editing on MLU590

[FLUX.2-dev NVFP4](https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4/tree/142b87e70bc3006937b7093d89ff287b5f59f071)
edits a reference image from a text instruction. The [shared workflow](../../../models/flux2_dev_nvfp4_edit/workflow.json)
takes the output dimensions from the input and uses 20 Euler steps with guidance 4.
On large images, MLU590 processes attention in blocks of 256 queries.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository root. The
launcher fetches the model and the [FP8 Mistral encoder and VAE](https://huggingface.co/Comfy-Org/flux2-dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7)
from Hugging Face. For gated files, accept the model terms and set `HF_TOKEN`.

Example input · [castle.jpg](../../../models/flux2_dev_nvfp4_edit/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/flux2_dev_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_dev_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/blue-car.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 source images and
editing instructions. The judge scores each edit on a five-point scale.
The reported score is the mean divided by five.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_dev_nvfp4_edit
```
