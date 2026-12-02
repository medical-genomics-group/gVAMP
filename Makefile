# Makefile for gVAMP
#
# Usage:
#   make                  # builds main_real.exe (the main gVAMP executable)
#   make <name>.exe       # builds any program from apps/<name>.cpp or simulations/<name>.cpp
#   make MPICXX=mpicxx    # use a different MPI C++ compiler wrapper
#   make CXXFLAGS=...     # add extra compiler flags (appended to the required ones)
#   make clean
#
# The default build is identical to the documented manual compilation command:
#   mpic++ apps/main_real.cpp src/vamp.cpp src/utilities.cpp src/data.cpp src/options.cpp \
#          -Iinclude -march=native -DMANVECT -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG \
#          -o main_real.exe
#
# Note: src/vamp_probit.cpp, src/vamp_Huber.cpp and src/denoiserXXT.cpp are
# #included by src/vamp.cpp and must NOT be compiled as separate translation units.

MPICXX ?= mpic++

# Required flags: not taken from the environment, so they cannot be dropped accidentally.
GVAMP_CPPFLAGS := -Iinclude -DMANVECT -D_GLIBCXX_DEBUG
GVAMP_CXXFLAGS := -march=native -Ofast -g -fopenmp
GVAMP_LDLIBS   := -lstdc++fs

LIB_SRCS := src/vamp.cpp src/utilities.cpp src/data.cpp src/options.cpp
HEADERS  := $(wildcard include/*.hpp) src/vamp_probit.cpp src/vamp_Huber.cpp src/denoiserXXT.cpp

vpath %.cpp apps simulations

.PHONY: all clean

all: main_real.exe

%.exe: %.cpp $(LIB_SRCS) $(HEADERS)
	$(MPICXX) $< $(LIB_SRCS) $(GVAMP_CPPFLAGS) $(CPPFLAGS) $(GVAMP_CXXFLAGS) $(CXXFLAGS) $(LDFLAGS) $(GVAMP_LDLIBS) $(LDLIBS) -o $@

clean:
	rm -f *.exe
