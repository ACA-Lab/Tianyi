foreach(kernel IN ITEMS attention quant)
    add_custom_command(
        OUTPUT ${kernel}.o
        COMMAND cncc -std=c++11 -O2 -fPIC -c ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.mlu -o ${kernel}.o
        DEPENDS ${kernel}.mlu
        VERBATIM)
endforeach()

add_library(ggml-mlu ggml-mlu.cpp attention.o quant.o)
target_include_directories(ggml-mlu PRIVATE .. ../../include /usr/local/neuware/include)
find_library(CNRT_LIBRARY cnrt REQUIRED PATHS /usr/local/neuware/lib64)
target_link_libraries(ggml-mlu PRIVATE ggml-base ${CNRT_LIBRARY})
