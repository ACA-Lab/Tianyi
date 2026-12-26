# FLUX.2 Klein 4B image editing on MLU590

[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) edits a reference image from a text instruction. The [A100 configuration](../../../models/flux2_klein_4b_edit/config.json) requests a 1024 × 1024 image with four FlowMatch Euler steps and guidance 1.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise. Diffusers downloads the BF16 weights from Hugging Face. The model runs on one MLU590 and moves idle components to CPU memory. Qwen3 accumulates masked attention in FP32.

Example input · [castle.jpg](../../../models/flux2_klein_4b_edit/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/flux2_klein_4b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/flux2_klein_4b_edit/winter.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 reference images and seeds 42–91. The normalized judge mean was **0.806** on MLU590 and **0.824** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_4b_edit
```
