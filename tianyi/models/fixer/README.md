# NVIDIA Fixer

Fixer takes a rendered RGB image and removes reconstruction artifacts. The archived A100 route runs one BF16 step at timestep 250 with the Cosmos fast tokenizer. The author resizes the input to 1024 × 576 and returns the image at its original size. ImgEdit50 uses the original instructions for Judge scoring.

Example input · [render.jpg](render.jpg)

```bash
bash tianyi/models/fixer/run.sh --image /workspace/tianyi/models/fixer/render.jpg --output /outputs/fixed.png
python3 evaluation/imgedit/evaluate.py --model fixer
```

The archived ImgEdit50 score was **0.458** (2.29 ÷ 5). [Author code](https://github.com/nv-tlabs/Fixer/tree/b39dfcaf4eeec90dc943b057ff368c16252c6c6e) · [Checkpoint and license](https://huggingface.co/nvidia/Fixer/tree/ca20a25b55baa15dfc557db4c9b99168da8c2e14)
