# FoxBaze Qwen Edit virtual try-on on Ascend 910B

Save a board as `outputs/outfit.png` with the person above the two garment photos. The [try-on LoRA](https://huggingface.co/FoxBaze/Try_On_Qwen_Edit_Lora_Alpha) uses the full board as one image.

```bash
bash tianyi/platforms/Ascend_910B/qwen_tryon_alpha/run.sh --image /outputs/outfit.png --prompt "Style the subject in the top of the image, with every article of clothing on the bottom" --seed 42 --output /outputs/tryon.png
```

The [Fashion-TB evaluation](../../../../evaluation/fashion_tb/) assembles 50 boards from the original photos and scores the edits with ImgEdit Judge.

```bash
python3 -m evaluation.fashion_tb.evaluate_ascend910b --model qwen_tryon_alpha
```
