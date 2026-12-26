# black-forest-labs/FLUX.2-klein-base-9b-fp8

The A100 route restores each FP8 weight with its recorded per-weight scale, then runs the converted transformer in BF16. The pipeline loads the corresponding Klein text encoder, tokenizer, VAE and scheduler and enables model CPU offload with VAE tiling. The original RGB image and instruction condition a 1024 × 1024 output with 50 steps, guidance 4 and CUDA-seeded noise. [Scaled checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/tree/5fe9c6fba7d9726cf82304f4986c51144ae5c2d7) · [Pipeline components](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_base_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_9b_fp8_edit
```

Run `M000243-edit-25` scored 50 edits on one A100. The ImgEdit Judge mean was **3.83/5 (0.766)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
