# AnySplat camera poses on MetaX C500

AnySplat estimates camera intrinsics and world-to-camera poses from ordered photographs of a scene. This entry point uses the same released checkpoint as A100, with BF16 view aggregation and an FP32 camera head. The [checkpoint] and [author source] are public.

Build the [shared C500 image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Put your JPEGs under `views/` in the output directory and list them in camera order. The launcher downloads the checkpoint from Hugging Face and writes the poses and intrinsics to the specified NPZ file.

~~~sh
tianyi/platforms/MUXI_C500/anysplat/run.sh \
  --images /outputs/views/01.jpg /outputs/views/02.jpg /outputs/views/03.jpg /outputs/views/04.jpg \
  --output /outputs/poses.npz
~~~

The [CO3D evaluation] measures relative pose AUC@30° on 60 camera pairs from ten scenes.

~~~sh
python3 -m evaluation.co3d_anysplat.evaluate_MUXIC500
~~~

[checkpoint]: https://huggingface.co/lhjiang/anysplat/tree/d2e8c343672646041ad4ea518184968f94362f01
[author source]: https://github.com/Sage-PhysicalAI/AnySplat/tree/5f5e208a7dd57d52e43ea0d553a95eab526e8775
[shared C500 image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[CO3D evaluation]: ../../../../evaluation/co3d_anysplat/README.md
