# FLUX.2 Klein Base 9B

Use a Hugging Face account with access to the gated base. The native BF16 pipeline receives the complete RGB source in a one-image list, the original instruction and its seeded CUDA generator. It uses model CPU offload, 50 steps, guidance 4 and a 1024 × 1024 output. The Diffusers 0.37.1 wheel matches the Klein pipeline source recorded for the generation run. [Model and access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_base_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_9b_edit
```

Run `M000242-edit-08` generated all 50 outputs on one A100. Run `M000242-edit-11` reused those images for the formal ImgEdit Judge evaluation. The mean was **3.85/5 (0.770)**. Twelve responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
