# FoxBaze Qwen Edit virtual try-on

The author’s layout places a person above two garment photographs in a single RGB image. The fixed workflow resizes the board to 832 × 1248 with KJNodes nearest-exact on CPU. The positive encoder reads that image. The negative encoder and VAE use its Lanczos 1-megapixel version. ComfyUI uses the FP8 Qwen Edit backbone and FP8 text encoder, a model-only try-on LoRA at scale 1, Flow shift 3 and CFGNorm strength 1. The Euler sampler uses the simple schedule, 30 steps, CFG 2.5 and the per-outfit seed. The published adapter has the same bytes as the scored local file `Multi_Ref_Try_on_qwen_edit_000002500.safetensors`. [Author's workflow and weights](https://huggingface.co/FoxBaze/Try_On_Qwen_Edit_Lora_Alpha/tree/9ddcc92b6d5e85804055d25d97e841f9b4dfc869) · [KJ resize implementation](https://github.com/kijai/ComfyUI-KJNodes/blob/ff49e1b01f10a14496b08e21bb89b64d2b15f333/nodes/image_nodes.py)

Example input · [outfit-board.png](outfit-board.png)

```sh
bash tianyi/models/qwen_tryon_alpha/run.sh \
  --image /workspace/tianyi/models/qwen_tryon_alpha/outfit-board.png \
  --prompt 'Dress the person at the top in the shirt and jeans below.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```bash
python3 evaluation/fashion_tb/evaluate.py --model qwen_tryon_alpha
```

Run `M000686-edit-03` generated and scored all 50 outfits on one A100. The Judge saw the original composite and full edited image. The mean was **3.43/5 (0.686)**, including 46 responses that violated the rubric's score-order instruction. [Fashion-TB inputs and scoring](../../../evaluation/fashion_tb/README.md)
