# Emu3.5 VisionTokenizer

Encode an RGB image to discrete tokens and decode the quantized latent to a 256 × 256 reconstruction. The checkpoint uses FP32 on one A100. The command saves the image and its token indices. [BAAI checkpoint and model card](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer/tree/a5c45bdb8084763048e094ae124778bfeca7d5ee)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/emu35_vision_tokenizer/run.sh --image /workspace/tianyi/models/emu35_vision_tokenizer/castle.jpg --output /outputs/reconstruction.png
python3 evaluation/nyuv2_reconstruction/evaluate.py --model emu35_vision_tokenizer
```

The original A100 run reconstructed all 100 NYUv2 frames. Mean RGB PSNR was **22.397153709076647 dB**, mean SSIM was **0.7166763856511744**, and mean squared error was **438.07620396931975** on the 8-bit scale. [Evaluation protocol](../../../evaluation/nyuv2_reconstruction/README.md)
