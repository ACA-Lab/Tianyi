# FLUX.2 Klein 4B 360° ERP Outpaint on MetaX C500

This LoRA extends a single photo into a 360° panorama. The runner uses
the [author's projection](https://github.com/nomadoor/ComfyUI-Panorama-Stickers/tree/732146a0f1dcbafe9ce331401e4465d95e42abe1)
to place the photo on a green canvas. The Diffusers pipeline fills the
remaining area and joins the left and right edges.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the [Klein Base 4B weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)
and the [ERP LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora/tree/124129f3ebce357c007ffca177d19567246f8bff).

Example input · [kitchen-00.jpg](../../../models/klein_360_erp_outpaint/kitchen-00.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_360_erp_outpaint/run.sh \
  --image /workspace/tianyi/models/klein_360_erp_outpaint/kitchen-00.jpg \
  --prompt 'Extend the kitchen to either side.' \
  --seed 42 --output /outputs/panorama.png
```

## Evaluation

Both platforms use the [same Diffusers settings](../../../models/klein_360_erp_outpaint/config.json)
for the 50 ImgEdit inputs. They generate 2048 × 1024 panoramas in BF16
with LoRA strength 0.9, 20 steps, guidance 5 and CPU seeds 42–91.

To reproduce the [published comparison](../../../../evaluation/imgedit/MUXI_C500.md#klein-4b-erp-outpaint-on-c500),
prepare the inputs and generate the panoramas on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_360_erp_outpaint \
  --phase prepare --output-dir outputs/erp-c500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_360_erp_outpaint \
  --phase generate --output-dir outputs/erp-c500
```

Make the full `outputs/erp-c500` directory available at the same path on
the A100 host. Run both commands there to score the C500 panoramas and
evaluate the A100 reference with the same ImgEdit Judge.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/erp-c500" bash scripts/run_a100.sh \
  a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
python3 -m evaluation.imgedit.evaluate --model klein_360_erp_outpaint
```
