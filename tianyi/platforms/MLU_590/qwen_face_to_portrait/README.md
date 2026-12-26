# Qwen Image Edit Face-to-Portrait on MLU590

Face-to-Portrait applies a LoRA to the original Qwen Image Edit model so it can use a face reference when generating a portrait. The benchmark resizes the input to 512 × 512 and takes a fixed crop from that image. It passes the crop and the original edit instruction to the BF16 pipeline, which uses 16 steps, true CFG 4 and a CPU generator for each seed. The runner downloads the pinned base and LoRA from Hugging Face. [Author checkpoint](https://huggingface.co/DiffSynth-Studio/Qwen-Image-Edit-F2P)

[Build the image](../../../../dockerfiles/README.md#mlu590-images)

Example input · [portrait.jpg](../../../models/qwen_face_to_portrait/portrait.jpg)

```bash
tianyi/platforms/MLU_590/qwen_face_to_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_face_to_portrait/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/studio.png
```

ImgEdit downloads the 50 benchmark images and scores the edits against the original instructions. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_face_to_portrait
```
