# Shap-E Img2Img on MetaX C500

Shap-E reconstructs a 3D asset from a reference image. This entry point renders 20 turntable views at 128 × 128 using the published FP16 weights, 64 denoising steps and guidance 3.0. The C500 sampler matches the layout of the A100's seeded initial noise. [Model weights and card][weights]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [mug.png](../../../models/shap_e_img2img/mug.png)

~~~sh
tianyi/platforms/MUXI_C500/shap_e_img2img/run.sh \
  --image /workspace/tianyi/models/shap_e_img2img/mug.png --seed 42 \
  --output /outputs/shap_e_views
~~~

The [COCO evaluation][evaluation] measures CLIP R-Precision@1 on 25 validation images and captions.

~~~sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57 \
  bash scripts/run_muxic500.sh -m evaluation.coco_shap_e.evaluate_MUXIC500
~~~

[weights]: https://huggingface.co/openai/shap-e-img2img/tree/0e0aba80f08d368aaf6af9cb93583707481cc29b
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/coco_shap_e/README.md
