"""Load the WanVideo nodes used by BindWeave."""

from tianyi.platforms.MLU_590.precision import set_precision

from . import nodes, nodes_model_loading, nodes_sampler

set_precision(convolution_tf32=False)
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for module in (nodes, nodes_model_loading, nodes_sampler):
    NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)
