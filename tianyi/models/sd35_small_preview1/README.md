# Stable Diffusion 3.5 Small Preview 1

Load the publisher’s custom StableDiffusion3SPipeline with all three text encoders and the native FlowMatch Euler scheduler at shift 3. The archived evaluation used FP16 and an empty negative prompt. The checkpoint requires accepting its terms on Hugging Face. The archived run used 1024 × 1024 images, 28 steps, guidance 4.5 and a CPU generator. [Checkpoint](https://huggingface.co/kpsss34/Stable-Diffusion-3.5-Small-Preview1/tree/27e29cb6049adaf0fd84f49a2a62b4df425f2f40) · [Custom pipeline](https://github.com/kpsss34/ComfyUI-kpsss34/blob/3ad8381df077dfe24faaac8505a53a26dc34ee65/pipeline_stable_diffusion_3_S.py) · [Configuration](config.json)

```sh
bash tianyi/models/sd35_small_preview1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_small_preview1/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sd35_small_preview1
```
