# FLUX.2 Klein Virtual Tryoff on MetaX C500

Virtual Tryoff extracts clothing from a reference image. The BF16 Klein Base 9B pipeline fuses the tryoff adapter at scale 1 and passes the source directly to the model. It adds `TRYOFF` before the instruction and generates a 768 × 1024 image with 28 steps and guidance 5. The first run downloads the pinned [Klein base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) and [tryoff adapter](https://huggingface.co/fal/virtual-tryoff-lora/tree/3a950e5d5977558195da846418b34b2bfa5c7090). Set `HF_TOKEN` to a token with access to the base weights.

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [mannequin.png](../../../models/klein_virtual_tryoff/mannequin.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_virtual_tryoff/run.sh \
  --image /workspace/tianyi/models/klein_virtual_tryoff/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_virtual_tryoff --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_virtual_tryoff --phase generate
```

Share or copy `outputs/klein_virtual_tryoff/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_virtual_tryoff --phase score --a100-judge
```

The accepted C500 run scored **0.778** on the same 50 samples as A100, which scored **0.774**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
