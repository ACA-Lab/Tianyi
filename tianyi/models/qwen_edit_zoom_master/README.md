# Qwen Edit 2511 Zoom Master

Each RGB fixture is resized to 512 × 512 before inference. Inference prepends `Zoom into the red highlighted area.` and a space to the instruction. The judge reads the original instruction. Outputs are requested at 512 × 512. The adapter weight is 1. Sampling uses 16 steps and true CFG 4.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_zoom_master/run.sh \
  --image /workspace/tianyi/models/qwen_edit_zoom_master/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_zoom_master
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/QIE-2511-Zoom-Master/tree/ed59a5ea5a863fa033582322d3e164a761c00cf5)

Archived run `M001579-edit-111` generated and scored all 50 images. Its ImgEdit Judge mean was **3.01/5 (0.602)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
