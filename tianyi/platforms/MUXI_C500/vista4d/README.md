# Vista4D on MetaX C500

[Vista4D](https://huggingface.co/Eyeline-Labs/Vista4D) reshoots a video
from a new viewpoint using its 3D reconstruction and a target camera path.
It generates 49 frames at 672 × 384 with the 384p checkpoint and the
[Wan2.1 T2V 14B base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B).
The pipeline uses BF16, 50 steps, guidance 5 and a 20 GiB threshold for
moving layers between CPU and GPU.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root with the shared `tianyi:muxic500` image. Place `metadata.csv`,
`recon_and_seg/` and `cameras/` from the
[author dataset](https://huggingface.co/datasets/Eyeline-Labs/Vista4D-Eval-Data)
in `outputs/dataset/`. The launcher downloads the weights from Hugging Face
and writes clips to `outputs/videos/`.

~~~sh
TIANYI_OUTPUT_DIR="$PWD/outputs" bash tianyi/platforms/MUXI_C500/vista4d/run.sh \
  --metadata /outputs/dataset/metadata.csv \
  --reconstruction-dir /outputs/dataset/recon_and_seg \
  --camera-dir /outputs/dataset/cameras --output-dir /outputs
~~~

## Evaluation

The [camera evaluation](../../../../evaluation/vista4d_camera/) downloads
15 video and camera pairs and assigns seeds 42–56. CLIP compares the text
with the first, middle and last frames of each clip.

~~~sh
python3 -m evaluation.vista4d_camera.evaluate_MUXIC500
~~~
