from diffusers import QwenImageControlNetPipeline

from tianyi.models.instantx_qwen_controlnet_union.infer import generate
from tianyi.platforms.Ascend_910B.qwen_controlnet import main
from tianyi.platforms.Ascend_910B.qwen_edit import ConditioningReady, StagedConditioning


class Pipeline(StagedConditioning, QwenImageControlNetPipeline):
    def prepare_image(self, *args, **kwargs):
        if self.encoding:
            raise ConditioningReady
        return super().prepare_image(*args, **kwargs)


if __name__ == "__main__":
    main("instantx_qwen_controlnet_union", Pipeline, generate)
