# Qwen Image Edit Face-to-Portrait on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) with the [LoRA](https://huggingface.co/DiffSynth-Studio/Qwen-Image-Edit-F2P).

```bash
bash tianyi/platforms/Ascend_910B/qwen_face_to_portrait/run.sh --image /outputs/input.jpg --prompt 'Turn this face into a formal portrait.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_face_to_portrait
```
