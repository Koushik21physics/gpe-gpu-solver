#!/bin/bash
nvcc -arch=sm_60 -std=c++17 -O3 \
    main.cpp imag_time_gpu.cu \
    -o imag_gpu_soliton_enlarge_more_more \
    -lcufft -lcurand -Xcompiler -fopenmp

