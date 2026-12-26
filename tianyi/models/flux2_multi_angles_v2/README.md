# FLUX.2 Multi-Angles LoRA v2

The 72-pose fal adapter runs on FLUX.2-dev at weight 1. Each RGB source is resized to 512 × 512. The evaluator supplies the original ImgEdit instruction and a CPU seed for each image. Generation uses 20 steps, guidance 4 and a 512-token maximum.

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/flux2_multi_angles_v2/run.sh \
  --image /workspace/tianyi/models/flux2_multi_angles_v2/mug.png \
  --prompt 'Show the mug from the left.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_multi_angles_v2
```

The original run used one 40 GB A100, BF16, sequential CPU offload, four CPU threads, Diffusers 0.39.0 and Transformers 4.56.0. The 32 files used by the public Diffusers base match the scored ModelScope snapshot. Accept the gated FLUX.2-dev license and allow host memory for CPU offload. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/26afe3a78bb242c0a8bb181dcc8937bb16e5c66c) · [Adapter revision](https://huggingface.co/lovis93/Flux-2-Multi-Angles-LoRA-v2/tree/16098eba70ba42d9da780a7974259930782c144c)

Archived run `M001200-edit-20` scored 50 images. Its ImgEdit Judge mean was **3.80/5 (0.760)**. Thirteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
