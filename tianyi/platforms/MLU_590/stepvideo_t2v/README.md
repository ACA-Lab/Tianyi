# StepVideo T2V on MLU590

StepVideo T2V is StepFun's text-to-video model. Inference uses four MLU590 cards with BF16 tensor parallelism. The first run downloads the DiT, StepLLM, CLIP and VAE from Hugging Face. [StepVideo weights](https://huggingface.co/stepfun-ai/stepvideo-t2v/tree/7a2b639ca2685350e87a4df7e4026285309f7fb6)

Use the shared `tianyi:mlu590-comfyui` image and set `MLU_CARDS` to four available card indices. The benchmark uses 50 steps, guidance 9 and time shift 13. The author exporter crops the video from 992 × 544 to 960 × 540 and writes 34 frames at 25 fps.

```sh
MLU_CARDS=0,1,2,3 tianyi/platforms/MLU_590/stepvideo_t2v/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/stepvideo.mp4
```

```sh
MLU_CARDS=0,1,2,3 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model stepvideo_t2v
```

Evaluation uses the same 15 prompts and seeds as A100. VBench runs on the CPU in the shared image, as in the MLU590 accuracy run. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
