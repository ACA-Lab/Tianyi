# IDM-VTON on MetaX C500

[IDM-VTON](https://github.com/yisol/IDM-VTON) shows how a garment would look
on a person. The clothing mask marks the region to edit, and DensePose
provides the body pose.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and select a card. The first run downloads the
[weights](https://huggingface.co/yisol/IDM-VTON/tree/585a32e74aee241cbc0d0cc3ab21392ca58c916a)
from Hugging Face. Supply the person, garment, mask and DensePose images
in that order. Use a 768 × 1024 garment image and a DensePose image of the
same size. Describe the garment in the prompt.

Example inputs · [avatar-person.jpg](../../../models/idm_vton/avatar-person.jpg) · [example-shirt.png](../../../models/idm_vton/example-shirt.png) · [avatar-garment-mask.png](../../../models/idm_vton/avatar-garment-mask.png) · [avatar-densepose.jpg](../../../models/idm_vton/avatar-densepose.jpg)

```sh
bash tianyi/platforms/MUXI_C500/idm_vton/run.sh \
  --image /workspace/tianyi/models/idm_vton/avatar-person.jpg \
          /workspace/tianyi/models/idm_vton/example-shirt.png \
          /workspace/tianyi/models/idm_vton/avatar-garment-mask.png \
          /workspace/tianyi/models/idm_vton/avatar-densepose.jpg \
  --prompt 'Short Sleeve Round Neck T-shirts' \
  --seed 42 --output /outputs/tryon.png
```

The [shared A100 pipeline](../../../models/idm_vton/infer.py) uses FP16
weights, 30 DDPM steps and guidance 2.0. It saves a 768 × 1024 image.
The author's pipeline samples the pose latent separately from the seeded
generator, so repeating a seed can produce a different image.

## Evaluation

The [VITON-HD benchmark](../../../../evaluation/viton_hd_edit/README.md)
pairs 50 people with garments from other photographs. ImgEdit Judge scores
each edit against the person and garment.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model idm_vton
```

The C500 run scored **3.41/5 (0.682)** with the Transformers 4.51.3 slow
image processor, BF16 and FlashAttention 2.
