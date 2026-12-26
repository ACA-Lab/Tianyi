# Compile GGML and the mesh kernels with the same MACA targets.
set(ggml_cuda ${CMAKE_CURRENT_SOURCE_DIR})
set(ggml_flags -DGGML_USE_CUDA -DGGML_MAX_NAME=128 -I${ggml_cuda}/../../include
    -I${ggml_cuda}/.. -I${ggml_cuda})

function(maca_compile file out)
    set(maca /opt/maca-3.5.3)
    set(mxcc_flags -x maca --maca-path=${maca} -offload-arch=xcore1000 -offload-arch=xcore1500
        -std=c++17 -fPIC -O2 -I${CMAKE_SOURCE_DIR}/include -I${maca}/tools/cu-bridge/include)
    get_filename_component(name "${file}" NAME_WE)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/${name}.o")
    add_custom_command(OUTPUT "${obj}"
        COMMAND ${maca}/mxgpu_llvm/bin/mxcc ${mxcc_flags} ${ARGN} -c "${file}" -o "${obj}"
        DEPENDS "${file}" VERBATIM)
    set_source_files_properties("${obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set(${out} ${${out}} "${obj}" PARENT_SCOPE)
endfunction()

# Only matching K/V types have vector kernel instantiations in this build.
set(types F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0)
set(vector_types F16 BF16 Q4_0 Q8_0)
foreach(k IN LISTS types)
    foreach(v IN LISTS types)
        set(enabled 0)
        if(k STREQUAL v AND k IN_LIST vector_types)
            set(enabled 1)
        endif()
        list(APPEND fa_flags -DGGML_CUDA_FA_${k}_${v}=${enabled})
    endforeach()
endforeach()
list(APPEND fa_flags "-DGGML_CUDA_FA_QUANTS=\"f16-f16,q4_0-q4_0,q8_0-q8_0,bf16-bf16\"")

file(GLOB kernels "*.cu" "template-instances/*.cu")
foreach(file IN LISTS kernels)
    get_filename_component(name "${file}" NAME_WE)
    set(flags ${ggml_flags})
    if(name MATCHES "^fattn-vec-" AND NOT name MATCHES "-(f16-f16|bf16-bf16|q4_0-q4_0|q8_0-q8_0)$")
        continue()
    endif()
    if(name MATCHES "^fattn-vec-instance-(q4_0|q8_0)-")
        list(APPEND flags -DFP16_AVAILABLE)
    endif()
    if(name MATCHES "^(ggml-cuda|mmq|fattn)$")
        list(APPEND flags ${fa_flags})
    endif()
    if(name MATCHES "^(ggml-cuda|mmq)$")
        list(APPEND flags -DGGML_CUDA_FORCE_CUBLAS)
    endif()
    maca_compile("${file}" objects ${flags})
endforeach()

ggml_add_backend_library(ggml-cuda ${objects})
set_target_properties(ggml-cuda PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(ggml-cuda PRIVATE runtime_cu mcruntime mcblas mccompiler)
