# FLUX.2 Klein 4B 360° ERP Outpaint

The author's pinhole projection puts each RGB input on a 2048 × 1024 green equirectangular canvas while preserving its aspect ratio. The runner prefixes the original instruction with the archived panorama trigger. The Judge compares the edited panorama with the original image and instruction. [Projection source](https://github.com/nomadoor/ComfyUI-Panorama-Stickers/tree/732146a0f1dcbafe9ce331401e4465d95e42abe1)

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/klein_360_erp_outpaint/run.sh \
  --image /workspace/tianyi/models/klein_360_erp_outpaint/kitchen-00.jpg \
  --prompt 'Extend the kitchen to either side.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_360_erp_outpaint
```

The BF16 Klein Base 4B pipeline uses the ERP adapter at weight 0.9, model CPU offload, 20 steps, guidance 5 and a CPU generator on one 40 GB A100. The original run used PyTorch 2.6.0, Diffusers 0.37.1 and Transformers 4.51.3. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d) · [Adapter revision](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora/tree/124129f3ebce357c007ffca177d19567246f8bff)

Archived run `M001366-edit-16` scored 50 images and produced an ImgEdit Judge mean of **2.32/5 (0.464)**. Eight responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
