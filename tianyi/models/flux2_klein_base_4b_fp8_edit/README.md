# black-forest-labs/FLUX.2-klein-base-4b-fp8

The A100 route restores each FP8 weight with its recorded per-weight scale, then runs the converted transformer in BF16. The pipeline loads the corresponding Klein text encoder, tokenizer, VAE and scheduler and enables model CPU offload with VAE tiling. The original RGB image and instruction condition a 1024 × 1024 output with 50 steps, guidance 4 and CUDA-seeded noise. [Scaled checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-fp8/tree/103db268c10d4d3921101b46057671f9ac460da6) · [Pipeline components](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_base_4b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_4b_fp8_edit
```

Run `M000240-edit-21` scored 50 edits on one A100. The ImgEdit Judge mean was **3.59/5 (0.718)**. The 15 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
