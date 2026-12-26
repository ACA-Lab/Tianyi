# FLUX.2 Klein RefControl Canny on MetaX C500

RefControl Canny edits a reference image while preserving its edges. The runner passes the Canny edge map first and the 512 × 512 RGB reference second. It prepends `refcontrol, ` to the edit instruction and uses the same BF16 weights, 50 steps, guidance 4 and CPU seed as A100. The runner downloads the weights on first use. [Klein Base 9B weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [RefControl adapter](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-canny-lora/tree/be1fed28213ee9a176198b5d077727198e3cb4f4)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card. Accept the base model terms on Hugging Face and provide `HF_TOKEN` with read access. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/klein_refcontrol_canny/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_refcontrol_canny/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_canny/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The Judge uses the original photograph and instruction. C500 runs the BF16 Judge on CPU with SDPA. The 50-image score was **0.762** on C500 and **0.754** on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model klein_refcontrol_canny
```
