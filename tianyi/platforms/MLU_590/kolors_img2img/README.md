# Kolors Img2Img on MLU590

Kolors edits an RGB image from a text instruction. This entry loads the published FP16 weights and requests 50 Euler steps at strength 0.3 and guidance 5. The pipeline derives its output dimensions from the input image. [Model revision](https://huggingface.co/Kwai-Kolors/Kolors-diffusers/tree/7e091c75199e910a26cd1b51ed52c28de5db3711)

## Inference

Example input · [castle.jpg](../../../models/kolors_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/kolors_img2img/run.sh \
  --image /workspace/tianyi/models/kolors_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model kolors_img2img
```

The evaluator generates and scores the same 50 ImgEdit cases as the A100 entry. The archived scores are 0.542 on MLU590 and 0.552 on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
