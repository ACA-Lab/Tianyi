# Emu3.5 VisionTokenizer on MLU590

The tokenizer encodes a 256 × 256 RGB image to discrete indices and decodes it to an RGB reconstruction. The FP32 inference command saves a PNG and a NumPy array of token indices. [BAAI checkpoint](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer/tree/a5c45bdb8084763048e094ae124778bfeca7d5ee)

Example input · [castle.jpg](../../../models/emu35_vision_tokenizer/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/emu35_vision_tokenizer/run.sh \
  --image /workspace/tianyi/models/emu35_vision_tokenizer/castle.jpg \
  --output /outputs/reconstruction.png
```

The evaluator reads the same 100 labeled NYUv2 RGB frames as the A100 run and reports mean PSNR, SSIM and MSE. [Evaluation protocol](../../../../evaluation/nyuv2_reconstruction/README.md)

```sh
python3 evaluation/nyuv2_reconstruction/evaluate_MLU590.py --model emu35_vision_tokenizer
```
