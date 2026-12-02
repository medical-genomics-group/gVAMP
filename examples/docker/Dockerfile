# Docker image for running gVAMP (e.g. on the DNAnexus platform).
#
# Build from the repository root with:
#   docker build -t gvamp examples/docker
FROM ubuntu
RUN ln -snf /usr/share/zoneinfo/Europe/London /etc/localtime && echo Europe/London > /etc/timezone && \
    apt-get update --yes && \
    apt-get install build-essential --yes --no-install-recommends && \
    apt install mpich --yes --no-install-recommends && \
    apt install libboost-all-dev --yes --no-install-recommends && \
    apt install git-all --yes --no-install-recommends
RUN git clone https://github.com/medical-genomics-group/gVAMP.git
RUN mpic++ ./gVAMP/apps/main_real.cpp ./gVAMP/src/vamp.cpp ./gVAMP/src/utilities.cpp ./gVAMP/src/data.cpp ./gVAMP/src/options.cpp -I./gVAMP/include -march=native -DMANVECT -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG -o  ./gVAMP/main_real.exe
COPY run_gvamp.sh /gVAMP/run_gvamp.sh
WORKDIR /gVAMP
CMD sh run_gvamp.sh
