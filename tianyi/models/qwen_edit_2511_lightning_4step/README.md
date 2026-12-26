# Qwen Image Edit 2511 Lightning 4-step BF16

The measured checkpoint is the **4-step V1.0 BF16** adapter at weight 1 on Qwen Image Edit 2511. Its native flow-matching scheduler sets both exponential shift parameters to log(3). Each original RGB source goes into a one-image list. The model receives the fixture's instruction, a one-space negative prompt, true CFG 1 and its CPU seed. The single A100 run used sequential CPU offload. [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/blob/d74eba145674fd7e31b949324e148e21e7118abd/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_2511_lightning_4step/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_lightning_4step/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_lightning_4step
```

Run `M001128-edit-17` scored all 50 edits. The ImgEdit Judge mean was **3.99/5 (0.798)**. Sixteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
