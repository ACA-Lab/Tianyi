# UMO for OmniGen2 on MLU590

UMO fuses a rank-512 image-editing adapter into OmniGen2. The BF16 pipeline runs on one MLU590. Inactive model components stay in host memory until the card needs them. It shares the A100 settings, including 50 steps, text guidance 5, image guidance 2 and resolution alignment to the input photo. The base comes from [ModelScope](https://modelscope.cn/models/OmniGen2/OmniGen2/files?Revision=0075c382eed632e6105c7a97e32796504eb6e0d6) and the adapter comes from [Hugging Face](https://huggingface.co/bytedance-research/UMO/tree/3ae6b3a107aef38c3ee2bb1ab824ac473457e895).

Example input · [castle.jpg](../../../models/umo_omnigen2/castle.jpg)

```bash
MLU_CARD=0 bash tianyi/platforms/MLU_590/umo_omnigen2/run.sh \
  --image /workspace/tianyi/models/umo_omnigen2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The evaluator runs the 50 ImgEdit fixtures and scores them with the original Judge on MLU. The seed fixes denoising noise. The author's VAE samples the input latent from the process RNG.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model umo_omnigen2
```
