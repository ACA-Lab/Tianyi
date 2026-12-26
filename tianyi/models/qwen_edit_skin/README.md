# Qwen Edit Skin

The model receives a 512 × 512 RGB resize of the fixture. Inference prepends `make the subjects skin details more prominent and natural` and a space to each request. The judge reads the original instruction. The adapter weight is 0.8. Sampling uses 12 steps, true CFG 4 and a single-space negative prompt.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_skin/run.sh \
  --image /workspace/tianyi/models/qwen_edit_skin/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_skin
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/tlennon-ie/qwen-edit-skin/tree/60fb653d46045074449f45068d91ce27f11eb1ca)

Archived run `M002088-edit-11` generated and scored all 50 images. Its ImgEdit Judge mean was **3.46/5 (0.692)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
