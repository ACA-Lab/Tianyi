# Qwen Image Edit Face-to-Portrait on Ascend 910B

Save a face photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) with the [LoRA](https://huggingface.co/DiffSynth-Studio/Qwen-Image-Edit-F2P/tree/49a5c85ec6ec1bbed9e43ea17c0ee1a5c3936d7c).

```bash
bash tianyi/platforms/Ascend_910B/qwen_face_to_portrait/run.sh --image /outputs/input.jpg --prompt 'Turn this face into a formal portrait.' --output /outputs/edit.png
```

Run the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) cases with seeds 42–91.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_face_to_portrait
```
