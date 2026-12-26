# Light Fix Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Fuse this image into background` followed by the fixture instruction. All 50 archived generation records used this prefix. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/gokaygokay/Light-Fix-Kontext-Dev-LoRA/tree/3286caf48a7621785e086cd2515f72afb2088edf) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/light_fix_kontext_lora/run.sh \
  --image /workspace/tianyi/models/light_fix_kontext_lora/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model light_fix_kontext_lora
```

The released checkpoint contains a rank-16 output projection. The archived loader supplied two all-zero LoRA tensors for the missing final adaptive normalization branch required by the pinned Diffusers converter.

Archived run `M000728-edit-24` generated and scored all 50 images. Its ImgEdit Judge mean was **3.43/5 (0.686)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
