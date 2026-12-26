# Emu3.5 Vision Tokenizer on Ascend 910B

The runner downloads [Emu3.5](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer) and saves a 256 × 256 reconstruction and 256 token IDs. Place `input.png` in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/emu35_vision_tokenizer/run.sh --image /outputs/input.png --output /outputs/emu35.png
```

Measure RGB MSE, PSNR and SSIM on 100 fixed [NYUv2](https://huggingface.co/andrew-healey/nyuv2) frames.

```bash
python3 -m evaluation.nyuv2_reconstruction.evaluate_ascend910b --model emu35_vision_tokenizer
```
