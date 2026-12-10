# Diffree

Diffree predicts an edited image and an object mask from the original RGB photograph and instruction. The native Euler ancestral sampler uses 100 steps with text guidance 7.5 and image guidance 1.5. The author resizes the source using a 512-pixel target and multiples of 64. The scored output blends the edited pixels with the source using the predicted mask, three dilation iterations and a radius-3 Gaussian blur. The complete Diffree checkpoint supplies the CLIP text weights. The tokenizer vocabulary and text architecture configuration come from OpenAI’s CLIP ViT-L/14. [Author implementation](https://github.com/OpenGVLab/Diffree/tree/29aee635bc566769d7a2a210fd32c93557eae2a2) · [Diffree checkpoint](https://huggingface.co/LiruiZhao/Diffree/tree/aed47117a0d6a236f341f6ba083f651585ca56f5) · [Tokenizer and configuration](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/diffree/run.sh --image /workspace/tianyi/models/diffree/castle.jpg --prompt 'add a stop sign' --seed 42 --output /outputs/diffree.png
python3 evaluation/imgedit/evaluate.py --model diffree
```

Archived run `M001160-edit-09` used one A100 per edit for the 50 general ImgEdit instructions, including edits beyond object insertion. Its Judge mean was **2.59/5 = 0.518**, with 21 responses that violated the score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
