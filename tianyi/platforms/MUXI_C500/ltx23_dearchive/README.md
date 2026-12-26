# LTX-2.3 DeArchive on MetaX C500

DeArchive restores color and detail to archival-style video. The C500 entry uses the published DeArchive adapter and LTX-2.3 22B dev weights. It applies the adapter twice at strength 1 and runs 50 Euler steps at guidance 4, followed by the same tiled VAE decode as A100. [DeArchive adapter][adapter] · [Base checkpoint][base]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. The sampler reads the frames at 24 fps.

Example input · [archive-frames](../../../models/ltx23_dearchive/archive-frames/)

~~~sh
tianyi/platforms/MUXI_C500/ltx23_dearchive/run.sh \
  --frames /workspace/tianyi/models/ltx23_dearchive/archive-frames --seed 42 \
  --output /outputs/restored.mp4
~~~

The [DAVIS evaluation][evaluation] restores five paired clips with the same 85 grayscale guide frames as A100. It reports RGB PSNR and SSIM.

~~~sh
python3 -m evaluation.davis_video_restoration.evaluate_MUXIC500 --model ltx23_dearchive
~~~

[adapter]: https://huggingface.co/oumoumad/ltx-2.3-dearchive-lora/tree/c106f0fa10519cb9cbb5aedaea2a4c562790c9f2
[base]: https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9
[image]: ../whitebox_cartoonizer/README.md#inference
[evaluation]: ../../../../evaluation/davis_video_restoration/README.md
