# FLUX.2 Klein manga colorization by reference

The adapter loads on the BF16 FLUX.2 Klein Base 9B pipeline with model CPU offload. It receives the grayscale page and the separate color reference resized to 512 × 512, prepends the author’s `mngclranm,` trigger, then samples at that resolution with 50 steps, guidance 4 and a CPU generator. The launcher fetches the base from the ModelScope revision matching the archived files. [Adapter](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/tree/f12718f072b6f3d0067c5bccedc5a479bf518685) · [Base](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=332e29c86837a0143b3984ebda6f875fd9df76ab)

Example inputs · [avatar-line.png](avatar-line.png) · [avatar.png](avatar.png)

```sh
bash tianyi/models/klein_manga_colorization/run.sh \
  --image /workspace/tianyi/models/klein_manga_colorization/avatar-line.png \
          /workspace/tianyi/models/klein_manga_colorization/avatar.png \
  --prompt 'Colorize the line drawing using the second image as a color reference.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.peppercarrot_color.evaluate --model klein_manga_colorization
```

Run `M002064-edit-02` scored 50 grayscale Pepper&Carrot pages on one A100-SXM4-40GB. ImgEdit Judge used the task-specific colorization rubric and the original instruction. The mean was **3.55/5 (0.710)**, including six responses that violated the dimension-order instruction. [Dataset and scoring](../../../evaluation/peppercarrot_color/README.md)
