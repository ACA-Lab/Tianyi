# Arc2Face on MetaX C500

[Arc2Face](https://github.com/foivospar/Arc2Face/tree/8f3acd701d17fda7fde4c9f1d170fc88fecbe9ad) generates a new portrait from the identity of the largest face in a reference image. The C500 launcher uses the [A100 sampler](../../../models/arc2face/config.json) with FP16, 25 DPM-Solver Multistep steps and guidance 3.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the [Arc2Face weights](https://huggingface.co/FoivosPar/Arc2Face), [InsightFace detector](https://huggingface.co/vladmandic/insightface-faceanalysis) and [Stable Diffusion 1.5 components](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).

Example input · [portrait.jpg](../../../models/arc2face/portrait.jpg)

~~~sh
bash tianyi/platforms/MUXI_C500/arc2face/run.sh \
  --image /workspace/tianyi/models/arc2face/portrait.jpg --seed 42 \
  --output /outputs/portrait.png
~~~

## Evaluation

The [identity evaluator](../../../../evaluation/arc2face_identity/README.md) generates one portrait per reference and compares face embeddings. It averages all 48 scores, counting missing detections as zero.

~~~sh
python3 -m evaluation.arc2face_identity.evaluate_MUXIC500
~~~
