# Qwen Edit 2509 Light Migration

The scored ComfyUI graph loads the FP8 Qwen Edit 2509 diffusion model, full Qwen 2.5 VL 7B encoder, Qwen VAE, the light migration adapter and the eight-step Lightning V1.0 adapter. Both adapters run at strength 1. Both source images pass through Lanczos scaling to one megapixel. The graph uses Euler with the simple scheduler, shift 3, CFG 1, eight steps and full denoising. The checkpoint published on Hugging Face matches the SHA-256 recorded at the adapter’s original ModelScope revision. The server uses `--novram --reserve-vram 6`. [Lighting adapter](https://huggingface.co/dx8152/Qwen-Edit-2509-Light-Migration/tree/402a49e4afaf739e7dc21da3549ae9353db9759b) · [FP8 weights](https://huggingface.co/aidiffuser/Qwen-Image-Edit-2509/tree/24b201bef83f0818a0470650c653541a9721dd41) · [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/9a392ba6feafa277f7400d8eb5b4bcd003482583)

Example inputs · [material-preview.jpg](material-preview.jpg) · [warm-studio.jpg](warm-studio.jpg)

```sh
bash tianyi/models/qwen_light_migration/run.sh \
  --image /workspace/tianyi/models/qwen_light_migration/material-preview.jpg \
          /workspace/tianyi/models/qwen_light_migration/warm-studio.jpg \
  --prompt '参考图2的色调和光照，对图1的场景重新照明。' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.pst50.evaluate --model qwen_light_migration
```

For source number *i*, the reference is the PST50 style image 25 places later, wrapping after 50. The Judge receives the original source, reference and result. Run `M000546-edit-19` scored 50 pairs on one A100-SXM4-40GB. The mean was **3.21/5 (0.642)**, including one reply that violated the Judge’s dimension-order instruction. [PST50 data and scoring](../../../evaluation/pst50/README.md)
