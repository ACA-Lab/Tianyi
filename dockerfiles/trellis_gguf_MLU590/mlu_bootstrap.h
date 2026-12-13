#pragma once

namespace trellis {

// Run before loading the MLU backend plugin or any MLU-dependent native library.
void prepare_mlu_runtime();

} // namespace trellis
