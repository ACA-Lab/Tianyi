# Waifu-Inpaint-XL image-to-image

The A100 runner loads the release's FP16 SDXL inpainting components and Euler discrete scheduler. It passes the original RGB image and an equally sized white mask to the pipeline, which preprocesses them for 768 × 768 inference. The archived call uses 28 steps, strength 0.9999, guidance 5.0 and the fixture's CUDA seed. This Hugging Face repository requires accepting its access terms. Authenticate in the Hugging Face cache used by the launcher before the first download. [Model revision](https://huggingface.co/ShinoharaHare/Waifu-Inpaint-XL/tree/a33e08f2ce957d0bd9974edddbe70fcd9b8f1680)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/waifu_inpaint_xl/run.sh \
  --image /workspace/tianyi/models/waifu_inpaint_xl/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model waifu_inpaint_xl
```

Archived run `M001855-edit-06` generated and scored all 50 images. Its ImgEdit Judge mean was **2.01/5 (0.402)**. The 11 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
