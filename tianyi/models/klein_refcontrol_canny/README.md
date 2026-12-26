# FLUX.2 Klein RefControl Canny

Each source is resized to 512 × 512 and converted to grayscale for OpenCV Canny edge detection with thresholds 100 and 200. The pipeline receives the RGB edge map first and the resized color reference second. The model prepends `refcontrol, ` to each original instruction. The Judge uses the unmodified source and original instruction. The edge maps and reference pixels match all 50 archived input pairs.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_refcontrol_canny/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_canny/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_refcontrol_canny
```

The BF16 pipeline uses model CPU offload, 50 steps, guidance 4 and a fixture-seeded CPU generator. The recorded software versions are Diffusers 0.39.0 and Transformers 4.56.0. Accept the gated base-model license before running. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Adapter revision](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-canny-lora/tree/be1fed28213ee9a176198b5d077727198e3cb4f4)

Archived run `M002066-edit-07` generated and scored 50 images. Its ImgEdit Judge mean was **3.77/5 (0.754)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
