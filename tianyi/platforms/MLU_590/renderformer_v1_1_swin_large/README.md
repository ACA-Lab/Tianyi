# RenderFormer v1.1 Swin Large on MLU590

RenderFormer renders an HDR image from an HDF5 scene containing geometry, materials and a camera.

~~~sh
tianyi/platforms/MLU_590/renderformer_v1_1_swin_large/run.sh \
  --input /outputs/scene.h5 --output /outputs/hdr.npy
python3 evaluation/gso_renderformer/evaluate_MLU590.py --model renderformer_v1_1_swin_large
~~~

The evaluation renders 100 GSO scenes and compares their HDR arrays with Blender Cycles references.

Place the scene at `outputs/scene.h5`.
