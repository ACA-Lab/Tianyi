# Kolors image-to-image on MetaX C500

Kolors edits a photo from a text instruction. The [shared pipeline](../../../models/kolors_img2img/README.md)
loads the FP16 weights, uses ChatGLM to encode the instruction and processes
the original RGB image with VAE tiling enabled.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned card's render node. The first run
downloads the [Kolors checkpoint](https://huggingface.co/Kwai-Kolors/Kolors-diffusers/tree/7e091c75199e910a26cd1b51ed52c28de5db3711)
from Hugging Face.

Example input · [castle.jpg](../../../models/kolors_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kolors_img2img/run.sh \
  --image /workspace/tianyi/models/kolors_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/kolors_img2img/garden.png
```

## Evaluation

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses the
same 50 images and instructions as A100 with device seeds 42–91.
Kolors uses the Euler scheduler with 50 requested steps, strength 0.3,
guidance 5.0 and an empty negative prompt.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kolors_img2img
```

With Transformers 4.51.3 and its slow image processor, ImgEdit Judge
scored the 50 edits **2.75/5 (0.550)** on C500. The mean includes all 14
responses that violated the rubric's ordering constraint.
