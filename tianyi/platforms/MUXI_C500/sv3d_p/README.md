# SV3D_p on MetaX C500

SV3D_p turns a segmented RGBA image and a camera path into a 21-frame orbit. The camera JSON contains 21 azimuths and 21 elevations in degrees, with the input orientation at the end. The author sampler generates 576 × 576 frames in 20 denoising steps. [Author source][source] · [Hugging Face checkpoint][checkpoint]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Accept the checkpoint terms on Hugging Face and set `HF_TOKEN` before the first download.

Example inputs · [mug.png](../../../models/sv3d_p/mug.png) · [orbit.json](../../../models/sv3d_p/orbit.json)

~~~sh
tianyi/platforms/MUXI_C500/sv3d_p/run.sh \
  --image /workspace/tianyi/models/sv3d_p/mug.png \
  --camera /workspace/tianyi/models/sv3d_p/orbit.json --seed 42 \
  --output-dir /outputs/sv3d
~~~

The sampler writes `generated.mp4`. The [GSO-15 evaluation][evaluation] scores 60 camera-matched views using full-frame RGB PSNR and SSIM.

~~~sh
python3 -m evaluation.sv3d_gso15.evaluate_MUXIC500
~~~

[source]: https://github.com/Stability-AI/generative-models/tree/e8cd657656fa5d61688191730d0e03242bf4ed44
[checkpoint]: https://huggingface.co/stabilityai/sv3d/tree/31213729b4314a44b574ce7cc2d0c28356f097ed
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/sv3d_gso15/README.md
