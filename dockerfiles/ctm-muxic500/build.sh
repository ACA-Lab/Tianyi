#!/usr/bin/env bash
set -eu
root=/opt/tianyi/ctm
flags=(-O3 -mfma -shared -fPIC)
g++ "${flags[@]}" -fopenmp fconv.cpp -o "$root/libfconv.so"
g++ "${flags[@]}" -mavx2 mvctm.cpp -o "$root/libctm.so"
g++ "${flags[@]}" -mavx2 -fopenmp fold176.cpp -o "$root/libfold176.so"
g++ "${flags[@]}" -mavx2 -fopenmp accum180.cpp -o "$root/accum180.so"
g++ "${flags[@]}" -mavx2 -fopenmp safe177.cpp -o "$root/safe177.so"
