# DCM Hunyuan on MetaX C500

[DCM Hunyuan](https://huggingface.co/cszy98/DCM/tree/91f83b8c25fa152a7467ca8ad840995742a327e7/DCM_HY) generates a short video from text in four denoising steps. The [author sampler](https://github.com/Vchitect/DCM/tree/c7039e8aaa1cc5e7959f1d7221c4323fe60c92c9) runs in BF16 with sequential CPU offload. It uses a CPU generator and saves 29 frames at 1280 × 720 and 24 fps.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The launcher downloads the weights using the [A100 revisions](../../../models/dcm_hunyuan/config.json).

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/dcm_hunyuan/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/dcm_hunyuan/swimming.mp4
~~~

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 clips using seeds 42 through 56. The CPU judges score the clips across all 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model dcm_hunyuan
~~~
