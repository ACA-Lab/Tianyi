# FLUX.2 Klein Base 4B on MetaX C500

FLUX.2 Klein Base 4B edits a reference image from a text instruction. C500 keeps the BF16 pipeline on the card and uses the A100 sampling settings of 50 denoising steps, guidance 4 and a 1024 × 1024 output. The first run downloads the pinned weights. [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux2_klein_base_4b_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_base_4b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_edit/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_4b_edit --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_4b_edit --phase generate
```

Share or copy `outputs/flux2_klein_base_4b_edit/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_4b_edit --phase score --a100-judge
```

The accepted C500 run scored **0.714** on the same 50 samples as A100, which scored **0.712**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
