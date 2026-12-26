# InstantID on MetaX C500

InstantID conditions SDXL on a reference face and a text prompt. The C500 and A100 entry points share the checkpoint configuration, the reference-face preprocessing, and the FP16 pipeline. [InstantID weights](https://huggingface.co/InstantX/InstantID/tree/57b32dfee076092ad2930c71fd6d439c2c3b1820) · [SDXL base weights](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and place the reference image in the directory mounted at `/outputs`. The first run downloads the weights and the InsightFace models. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/instantid/run.sh \
  --image /outputs/reference.png --prompt "A portrait in soft daylight" \
  --seed 42 --output /outputs/portrait.png
```

The evaluation uses 100 COCO person captions and the author's reference portrait. It measures the cosine similarity between face embeddings, with a score of zero for outputs where no face is detected. [Dataset and scoring](../../../../evaluation/coco_face_identity/README.md)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model instantid
```
