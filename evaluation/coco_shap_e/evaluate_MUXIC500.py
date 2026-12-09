"""Evaluate Shap-E Img2Img on COCO val2014 on MetaX C500."""

from evaluation.coco_shap_e.evaluate import main
from tianyi.platforms.MUXI_C500.shap_e_img2img.infer import load_pipeline

if __name__ == "__main__":
    main(load_pipeline)
