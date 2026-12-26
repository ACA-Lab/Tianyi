# Kolors image-to-image

The A100 runner loads the FP16 ChatGLM text encoder and tokenizer from their release subdirectories, the UNet, the tiled VAE and the Euler discrete scheduler. The source RGB image goes directly to the pipeline. Sampling uses 50 requested steps, strength 0.3, guidance 5.0, an empty negative prompt and the fixture’s CUDA seed. The scored software versions were Diffusers 0.39.0 and Transformers 4.57.1. [Model revision](https://huggingface.co/Kwai-Kolors/Kolors-diffusers/tree/7e091c75199e910a26cd1b51ed52c28de5db3711)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/kolors_img2img/run.sh \
  --image /workspace/tianyi/models/kolors_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kolors_img2img
```

Archived run `M001047-edit-04` generated and scored all 50 images. Its ImgEdit Judge mean was **2.76/5 (0.552)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
