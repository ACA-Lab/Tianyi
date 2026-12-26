# Diffree on MetaX C500

Diffree adds an object described by a text instruction and predicts a mask for blending the edit with the original image. It uses the author's input resize with a 512-pixel target, 100 Euler ancestral steps, text guidance 7.5 and image guidance 1.5. The checkpoint stays in FP32 and inference uses FP16 autocast. The runner downloads the pinned assets on first use. [Diffree checkpoint](https://huggingface.co/LiruiZhao/Diffree/tree/aed47117a0d6a236f341f6ba083f651585ca56f5) · [CLIP tokenizer and config](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/diffree/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/diffree/run.sh \
  --image /workspace/tianyi/models/diffree/castle.jpg \
  --prompt 'add a stop sign' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The benchmark uses the same 50 ImgEdit inputs, instructions and seeds as the A100 run. With the A100 Judge preprocessing, the archived C500 outputs scored **0.526** against **0.518** on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model diffree
```
