# MistoLine SDXL on MetaX C500

MistoLine conditions SDXL on Canny edges extracted from a reference photo. It runs in FP16 with model CPU offload, 20 denoising steps, guidance 6.5 and ControlNet strength 0.8. The first run downloads the [MistoLine weights][controlnet] and the [SDXL base][sdxl].

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

Example input · [bench.jpg](../../../models/mistoline_sdxl/bench.jpg)

~~~sh
tianyi/platforms/MUXI_C500/mistoline_sdxl/run.sh \
  --image /workspace/tianyi/models/mistoline_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/mistoline.png
~~~

The [GenEval evaluation][evaluation] downloads the matched COCO val2014 references and scores one image per prompt on the frozen 100-prompt subset.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mistoline_sdxl
~~~

[controlnet]: https://huggingface.co/TheMistoAI/MistoLine/tree/1d9d0b3d48b295cf70d80a0f839a3055672f8393
[sdxl]: https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/geneval/README.md
