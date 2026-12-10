# ConsisID-preview

Generate a 720 × 480 video from a reference face and a prompt. The archived run uses one A100, BF16 denoising with model offload, and 49 frames exported at 8 fps. The launcher uses the shared CUDA 12.4 image and downloads the model and face encoders from Hugging Face. [Model card](https://huggingface.co/BestWishYsh/ConsisID-preview)

Example input · [portrait.jpg](portrait.jpg)

```bash
GPU_ID=0 tianyi/models/consisid_preview/run.sh \
  --reference /workspace/tianyi/models/consisid_preview/portrait.jpg --prompt 'The person walks along a sunlit street.' \
  --output /outputs/consisid.mp4
```
