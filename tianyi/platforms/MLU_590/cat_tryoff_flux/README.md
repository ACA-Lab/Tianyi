# CAT-Tryoff-FLUX on MLU590

CAT-Tryoff-FLUX extracts a front view of the garment worn by a person. It uses the person image and agnostic mask to generate a garment crop and a supplemental try-on image. The author pipeline runs on one MLU590 in BF16 with 50 steps and guidance 30. [Checkpoint](https://huggingface.co/xiaozaa/cat-tryoff-flux/tree/476deea0f77173fa4644ecf52fdbe28c46945f13) · [FLUX.1 Fill base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

Use the shared `tianyi:mlu590-comfyui` image and set `HF_TOKEN` for a Hugging Face account with access to FLUX.1 Fill.

Example inputs · [avatar-person.jpg](../../../models/cat_tryoff_flux/avatar-person.jpg) · [avatar-garment-mask.png](../../../models/cat_tryoff_flux/avatar-garment-mask.png)

```sh
tianyi/platforms/MLU_590/cat_tryoff_flux/run.sh \
  --image /workspace/tianyi/models/cat_tryoff_flux/avatar-person.jpg \
          /workspace/tianyi/models/cat_tryoff_flux/avatar-garment-mask.png \
  --output /outputs/garment.png
```

```sh
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model cat_tryoff_flux
```

The evaluation uses the same 50 VITON-HD images, masks and ImgEdit rubric as A100. It scores the garment crop and saves the additional image under `supplemental/`. [VITON-HD data](https://github.com/shadow2496/VITON-HD)
