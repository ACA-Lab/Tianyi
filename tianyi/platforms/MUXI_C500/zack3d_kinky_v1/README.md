# Zack3D Kinky v1 on MetaX C500

[Zack3D Kinky v1](https://huggingface.co/Zack3D/Zack3D_Kinky-v1) is a text-to-image model based on Stable Diffusion. The runner uses the published Hugging Face components with the PNDM scheduler.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. The runner reads the
[A100 configuration](../../../models/zack3d_kinky_v1/config.json) for
512 × 512 images, 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/zack3d_kinky_v1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts. Both platforms use a CPU generator with
seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zack3d_kinky_v1
```
