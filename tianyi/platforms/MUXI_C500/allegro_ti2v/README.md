# Allegro TI2V on MetaX C500

Allegro TI2V animates a reference image from a text prompt. The launcher uses the same [author pipeline](https://github.com/rhymes-ai/Allegro/tree/f395a54b015f7e3296c52f59a45b78acf9dd07f6) and [Hugging Face weights](https://huggingface.co/rhymes-ai/Allegro-TI2V/tree/eaac4927c4f42eb20cd21d0c2c4e58a8af34cd62) as A100. It center-crops the image to 1280 × 720, conditions the first frame, and generates 88 frames at 15 fps with 100 denoising steps and guidance 8.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/allegro_ti2v/bear.jpg)

~~~bash
tianyi/platforms/MUXI_C500/allegro_ti2v/run.sh \
  --image /workspace/tianyi/models/allegro_ti2v/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/bear.mp4
~~~

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads the 15 reference images and prompts, generates the videos on C500, and scores the ten benchmark dimensions on CPU.

~~~bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model allegro_ti2v
~~~
