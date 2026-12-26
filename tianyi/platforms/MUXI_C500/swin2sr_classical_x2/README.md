# Swin2SR Classical 2× on MetaX C500

Swin2SR Classical reconstructs an RGB image at twice its input width and height. C500 uses the same Transformers processor, FP32 checkpoint, and reconstruction code as A100. [Published checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/tree/cee1c923c6a37361c6e5650b65dcf4be821e5d52)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint from Hugging Face on the first run. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bench-128.png](../../../models/swin2sr_classical_x2/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/swin2sr_classical_x2/run.sh \
  --image /workspace/tianyi/models/swin2sr_classical_x2/bench-128.png \
  --output /outputs/restored.png
```

## Evaluation

The evaluator generates the 2× bicubic inputs from the 100 DIV2K validation images. The mean RGB PSNR was **35.352629 dB** on C500 and **35.352817 dB** on A100. [DIV2K evaluation](../../../../evaluation/div2k_sr/README.md)

```sh
python3 -m evaluation.div2k_sr.evaluate_MUXIC500 --model swin2sr_classical_x2
```
