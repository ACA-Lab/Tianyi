# black-forest-labs/FLUX.2-klein-4b-fp8

The A100 route restores each FP8 weight with its recorded per-weight scale, then runs the converted transformer in BF16. The pipeline loads the corresponding Klein text encoder, tokenizer, VAE and scheduler and enables model CPU offload. The original RGB image and instruction condition a 1024 × 1024 output with 4 steps, guidance 1 and CUDA-seeded noise. [Scaled checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/tree/5b4408e59397a4a37ccb46afe426d8ed86379441) · [Pipeline components](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_4b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_4b_fp8_edit
```

Run `M000232-edit-22` scored 50 edits on one A100. The ImgEdit Judge mean was **4.03/5 (0.806)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
