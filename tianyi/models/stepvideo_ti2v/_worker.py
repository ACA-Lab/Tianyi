"""Apply the xFuser StepVideo partition to the native TI2V block types."""

from stepvideo.modules.blocks import CrossAttention, FeedForward, SelfAttention
from xfuser.model_executor.models.customized.step_video_t2v.tp_applicator import (
    TensorParallelApplicator,
)

from tianyi.models.stepvideo_ti2v.infer import CONFIG
from tianyi.models.stepvideo_worker import generate


class ImageTensorParallelApplicator(TensorParallelApplicator):
    def _apply_tp_to_attention(self, module):
        for child in module.children():
            if isinstance(child, SelfAttention):
                self._replace_self_attention(child)
            elif isinstance(child, CrossAttention):
                self._replace_cross_attention(child)
            else:
                self._apply_tp_to_attention(child)

    def _apply_tp_to_ffn(self, module):
        for child in module.children():
            if isinstance(child, FeedForward):
                self._replace_ffn_layers(child)
            else:
                self._apply_tp_to_ffn(child)


if __name__ == "__main__":
    generate(CONFIG, ImageTensorParallelApplicator)
