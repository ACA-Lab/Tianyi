# Sculpt4D on MetaX C500

[Sculpt4D](https://huggingface.co/TencentARC/Sculpt4D) generates a sequence of 3D meshes from eight ordered images. The C500 runner uses the [A100 inference code](../../../models/sculpt4d/infer.py). It groups blocks that share the same temporal mask and applies PyTorch attention to the selected tokens.

## Inference

Build the shared image from the repository root and select the render node for your card. Place eight RGBA images in `outputs/input_frames` in filename order. The alpha channel marks the foreground. The first run downloads Sculpt4D, [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) and [DINOv2](https://huggingface.co/facebook/dinov2-large).

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/sculpt4d/run.sh \
  --input-dir /outputs/input_frames --output-dir /outputs/meshes --seed 42
~~~

The default run uses 50 steps, BF16, guidance 5 and shared noise across frames. It writes one OBJ file per frame to `outputs/meshes`.

## Evaluation

The [MV4DBench evaluation](../../../../evaluation/mv4dbench_sculpt4d/) runs the same five sequences as the A100 benchmark with 12 steps and seeds 42–46. It reports symmetric Chamfer-L1 over 40 meshes.

~~~sh
python3 -m evaluation.mv4dbench_sculpt4d.evaluate_MUXIC500
~~~
