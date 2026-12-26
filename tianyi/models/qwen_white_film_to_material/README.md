# Qwen White Film to Material

The scored run used the original Qwen Image Edit BF16 base with the white-film adapter and Lightning V1.1 at weight 1 each. The RGB source fits within 768 × 768 with Lanczos resampling. The pipeline receives the original instruction, a one-space negative prompt, true CFG 1, eight steps and a CPU-seeded generator. It produces a 768 × 768 edit using sequential CPU offload. The launcher selects Diffusers 0.36 and Transformers 4.56. [White-film adapter](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-White_film_to_rendering/tree/20cb339255bdaa3f86f180e478603e444265d396) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [Lightning revision](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/qwen_white_film_to_material/run.sh \
  --image /workspace/tianyi/models/qwen_white_film_to_material/mug.png \
  --prompt 'Render this mug in brushed brass.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_white_film_to_material
```

Run `M000553-edit-07` scored the 50 general ImgEdit fixtures. The ImgEdit Judge mean was **3.77/5 (0.754)**. Sixteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
