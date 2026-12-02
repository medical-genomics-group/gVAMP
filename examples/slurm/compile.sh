#!/bin/bash
# Compile gVAMP on an HPC cluster that provides gcc, openmpi and boost as environment modules.

module purge

module load gcc openmpi boost

module list 

loc={a path to the gVAMP repository folder}


mpic++ $loc/apps/main_real.cpp $loc/src/vamp.cpp $loc/src/utilities.cpp $loc/src/data.cpp $loc/src/options.cpp -I$loc/include -march=native -DMANVECT -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG -o  $loc/main_real.exe
