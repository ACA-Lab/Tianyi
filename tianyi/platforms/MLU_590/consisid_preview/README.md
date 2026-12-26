# ConsisID-preview on MLU590

[ConsisID](https://github.com/PKU-YuanGroup/ConsisID) animates a portrait from a text prompt. The [video model and face encoders](https://huggingface.co/BestWishYsh/ConsisID-preview/tree/950bc3f0902db44799e223a12ad972f9c52b341d) download from Hugging Face on first use. The MLU runs the face encoders and the video pipeline. Inactive pipeline components stay in host memory.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The example uses 50 BF16 steps, guidance 6 and seed 42. It writes 49 frames at 720 × 480 and 8 fps.

Example input · [portrait.jpg](../../../models/consisid_preview/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/consisid_preview/run.sh \
  --reference /workspace/tianyi/models/consisid_preview/portrait.jpg \
  --prompt 'The person walks along a sunlit street.' \
  --output /outputs/consisid.mp4
```

## Evaluation

The evaluator downloads the [author's second portrait](https://github.com/PKU-YuanGroup/ConsisID/blob/60429e4b0d24d36ce8df7fb58f7ab42b86e2b70e/asserts/example_images/2.png) and uses the same prompt and seed as A100. It scores one clip on ten VBench dimensions and saves the scores and their mean in `outputs/consisid_preview/vbench/vbench_metrics.json`.

```bash
python3 evaluation/consisid_vbench/evaluate_MLU590.py --model consisid_preview
```
