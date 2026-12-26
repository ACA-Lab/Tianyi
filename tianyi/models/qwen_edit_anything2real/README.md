# Qwen Edit 2511 Anything2Real

Each RGB fixture is resized to 512 × 512 before inference. Outputs are requested at 512 × 512. The scored checkpoint is the final patched A variant. The adapter weight is 0.8. Sampling uses 12 steps and true CFG 4.

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/qwen_edit_anything2real/run.sh \
  --image /workspace/tianyi/models/qwen_edit_anything2real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_anything2real
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/lrzjason/Anything2Real/tree/b547e090d255ac10b190204c7868b03a61faf15e)

Archived run `M001203-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **3.63/5 (0.726)**. The 11 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
