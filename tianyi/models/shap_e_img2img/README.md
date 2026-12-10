# Shap-E Img2Img

Generate 20 native turntable views from an RGB image on one A100. The launcher fetches the FP16 checkpoint from Hugging Face. [Model card](https://huggingface.co/openai/shap-e-img2img) · [COCO evaluation](../../../evaluation/coco_shap_e/)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/shap_e_img2img/run.sh --image /workspace/tianyi/models/shap_e_img2img/mug.png --output /outputs/turntable
```
