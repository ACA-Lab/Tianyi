# FLUX.2 Klein Base 4B on MLU590

Klein Base 4B is a diffusion model that edits an RGB reference image from a text instruction. The MLU590 runner shares the A100 BF16 weights and sampling settings, with 1024 × 1024 output, 50 FlowMatch Euler steps and guidance 4. The accelerator generator uses the requested seed. The rotary tables are calculated on the host in the pipeline's native precision and moved to the card. [Weights and settings](../../../models/flux2_klein_base_4b_edit/README.md)

Example input · [castle.jpg](../../../models/flux2_klein_base_4b_edit/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/flux2_klein_base_4b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_edit/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

ImgEdit generates one edit for each of the 50 fixed source images and scores it against the original editing instruction. [Dataset and scoring](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_base_4b_edit
```
