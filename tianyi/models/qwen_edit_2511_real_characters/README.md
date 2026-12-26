# Qwen Edit 2511 Anything to Real Characters

Each RGB fixture is resized to 512 × 512 before inference. Inference prepends `transform the image to realistic photograph` and a space to the instruction. The judge reads the original instruction. Outputs are requested at 512 × 512. The adapter weight is 1. Sampling uses 16 steps and true CFG 4.

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/qwen_edit_2511_real_characters/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_real_characters/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_real_characters
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/WarmBloodAban/Anything_to_Real_Characters_2511/tree/e8f98cb5f976c9431f2bef47bd1a97caa1ee4ce7)

Archived run `M002222-edit-09` generated and scored all 50 images. Its ImgEdit Judge mean was **3.79/5 (0.758)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
