# FLUX.2 Klein manga colorization by reference

```sh
python3 -m evaluation.peppercarrot_color.evaluate --model klein_manga_colorization
```

The adapter loads on the BF16 FLUX.2 Klein Base 9B pipeline with model CPU offload. It receives the grayscale page and the separate color reference resized to 512 × 512, prepends the author’s `mngclranm,` trigger, then samples at that resolution with 50 steps, guidance 4 and a CPU generator. The base requires accepted Hugging Face access and a logged-in cache. [Adapter](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/tree/f12718f072b6f3d0067c5bccedc5a479bf518685) · [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Run `M002064-edit-02` scored 50 grayscale Pepper&Carrot pages on one A100-SXM4-40GB. ImgEdit Judge used the task-specific colorization rubric and the original instruction. The mean was **3.55/5 (0.710)**, including six responses that violated the dimension-order instruction. [Dataset and scoring](../../../evaluation/peppercarrot_color/README.md)
