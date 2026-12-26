# Qwen Image Edit Face-to-Portrait

This route loads the step-40000 adapter at weight 1 on the BF16 Qwen Image Edit base. Each fixture is resized to 512 × 512. The runner crops the rectangle (125, 65, 385, 335) and resizes that crop to 512 × 512 as the reference, including for fixtures without a face in the rectangle. It passes the original editing instruction and generates a 512 × 768 image using 16 steps, true CFG 4, a one-space negative prompt and CPU seeds 42–91. [Face-to-portrait adapter](https://huggingface.co/DiffSynth-Studio/Qwen-Image-Edit-F2P/tree/49a5c85ec6ec1bbed9e43ea17c0ee1a5c3936d7c) · [Qwen Image Edit base](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_face_to_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_face_to_portrait/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_face_to_portrait
```

Run `M000497-edit-81` evaluated all 50 outputs on one A100-SXM4-40GB. The ImgEdit Judge mean was **3.72/5 (0.744)**. The 14 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
