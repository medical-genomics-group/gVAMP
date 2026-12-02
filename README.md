# gVAMP

## Table of contents

1. [General info](#general-info)
2. [About gVAMP](#about-gvamp-inference-under-a-bayesian-linear-model-with-a-spike-and-slab-mixture-of-gaussians-prior)
3. [Repository structure](#repository-structure)
4. [Installation](#installation)
   - [Requirements](#requirements)
   - [Downloading the code](#downloading-the-code)
   - [Compiling gVAMP](#compiling-gvamp)
5. [Usage](#usage)
   - [Inferring genetic effects under a Bayesian linear model](#inferring-genetic-effects-under-a-bayesian-linear-model)
   - [Supported input options](#supported-input-options)
   - [Input formats](#input-formats)
   - [Calculation of marker p-values using LOO or LOCO method](#calculation-of-marker-p-values-using-loo-or-loco-method)
   - [Obtaining out-of-sample prediction accuracy](#obtaining-out-of-sample-prediction-accuracy)
6. [Running gVAMP on the DNAnexus platform](#running-gvamp-on-the-dnanexus-platform)
   - [Using a cloud workstation](#using-a-cloud-workstation)
   - [Using Docker](#using-docker)
7. [License](#license)

## General info

This repository contains a software implementation of the Vector Approximate Message Passing (VAMP) algorithm, tailored for performing inference in Genome-Wide Association Studies (GWAS).  

To help ensure convergence, the codebase incorporates several algorithmic and implementation optimizations. Many of these techniques parallel those found in established EM-VAMP implementations, most notably the [GAMPmatlab toolbox](https://sourceforge.net/projects/gampmatlab/) (P. Schniter, S. Rangan, J.T. Parker, et al., [r633], 16 March 2021).

## About gVAMP: inference under a Bayesian linear model with a spike-and-slab mixture of Gaussians prior

Bayesian linear regression is the most widely used model interpretable model for high-dimensional inference in life sciences, and it allows for information on the signal structure to be incorporated in the inference process. We wish to estimate the high-dimensional 
signal vector $\mathbf{\beta}\in \mathbb{R}^P$ from a vector of phenotype measurements $\mathbf{y} \in \mathbb{R}^N$ given by the following linear relationship: 
$$\Large y_i = \langle \mathbf{x}_i, \mathbf{\beta}  \rangle + \epsilon_i, \quad  \text{ for } i\in \{1,  \ldots, N\}.$$ 


Here, $`\mathbf{x}_i`$ is a row vector of the normalized genotype matrix $\mathbf{X}$, $`\langle \mathbf{x}_i, \mathbf{\beta}  \rangle = \mathbf{x}_i^T \mathbf{\beta}`$ denotes the Euclidean inner product, and $\mathbf{\epsilon} = (\epsilon_1, \ldots, \epsilon_N)$ is an unknown noise vector that is assumed to follow the multivariate normal distribution 
$$\Large \mathbf{\epsilon} \sim \mathcal N(0, \gamma_{\epsilon}^{-1} \cdot {\mathbf{I}}_N)$$ 

with unknown noise precision parameter $\gamma_{\epsilon}^{-1}$. To allow for a range of genetic effects, from heavy-tail distributions to sparse ones, we model the prior on the signal $\mathbf{\beta}$ to be of a spike-and-slab form. Namely, for $i=1, \dots, P$, we use mixture of Gaussian distributions to model the slab component. Namely, 

$$\Large\beta_i \sim (1-\lambda) \cdot \delta_0(\cdot) + \lambda \cdot \sum^{L}_{i=1} \pi_i \cdot \mathcal{N}(\cdot, 0, \sigma_i^2).$$

The gVAMP is an iterative procedure consisting of two steps: (i) denoising, and (ii) linear minimum mean square error estimation (LMMSE). The denoising step accounts for the prior structure given a noisy estimate of the signal $\mathbf{\beta}$, while the LMMSE step utilizes phenotype values to further refine the estimate. The key feature of EM-VAMP is in the so called _Onsager correction_: this is added to ensure the asymptotic normality of the noise corrupting the estimates of $\mathbf{\beta}$ given by the algorithm at every iteration. This property then -- together with an estimate of noise precision also obtained from the algorithm -- allows a precise performance analysis via _state evolution_ and, consequently, the optimization of the denoisers. Schematically, the inference procedure can be summarized as follows:

```mermaid
graph TD;
    Denoising-->LMMSE;
    LMMSE-->Denoising;
```

## Repository structure

```
gVAMP/
├── apps/              # executables' entry points (main_real.cpp is the main gVAMP program)
├── include/           # header files (data, options, utilities, vamp, lookup tables)
├── src/               # core library sources (VAMP algorithm, data handling, options, utilities)
├── simulations/       # simulation drivers (sim*.cpp)
├── examples/
│   ├── slurm/         # SLURM scripts for compilation, inference, p-values and testing
│   ├── dnanexus/      # running gVAMP on a DNAnexus cloud workstation
│   └── docker/        # Dockerfile and run script for running gVAMP in a container
├── Makefile
├── LICENSE
└── README.md
```

Note that `src/vamp_probit.cpp`, `src/vamp_Huber.cpp` and `src/denoiserXXT.cpp` are included directly by `src/vamp.cpp` and must not be compiled as separate translation units.

## Installation

### Requirements

gVAMP uses the *boost* and *openmpi* libraries. Additionally, one needs the *gcc* compiler (with OpenMP support) for compilation of the code.

### Downloading the code

To download the git repository one can simply use the `git clone` command. After entering the following command in the command line

```bash
git clone https://github.com/medical-genomics-group/gVAMP.git
```

the latest version of the gVAMP source code will be downloaded into your current directory.

### Compiling gVAMP

**Using `make`.** From the repository root, run

```bash
make
```

This produces the executable `main_real.exe` in the repository root, using the MPI compiler wrapper `mpic++` and the flags `-march=native -DMANVECT -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG`. A different MPI wrapper can be selected with e.g. `make MPICXX=mpicxx`, and extra flags can be appended with `make CXXFLAGS=...`. Other programs can be built with `make <name>.exe`, where `<name>.cpp` is a file in `apps/` or `simulations/`.

**Manually in an HPC (High-Performance Computing) environment.** Here is an example of the code that loads the modules *gcc*, *openmpi* and *boost* and compiles the gVAMP source code into an executable stored in *loc* and named *main_real.exe* (also available as [`examples/slurm/compile.sh`](examples/slurm/compile.sh)):

```bash
module purge

module load gcc openmpi boost

module list 

loc={a path to the gVAMP repository folder}


mpic++ $loc/apps/main_real.cpp $loc/src/vamp.cpp $loc/src/utilities.cpp $loc/src/data.cpp $loc/src/options.cpp -I$loc/include -march=native -DMANVECT -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG -o  $loc/main_real.exe
```

The executable is then run with

```bash
mpirun -np {number of MPI workers} $loc/main_real.exe [input options]
```

## Usage

### Inferring genetic effects under a Bayesian linear model

We provide an example of a SLURM script that request resources and run the gVAMP. Each bash script must start with _#!/bin/bash_. The script below requests 30 workers with 2 CPUs each and 5GB of memory per CPU. The script is also available as [`examples/slurm/gvamp_infer.sh`](examples/slurm/gvamp_infer.sh):

```bash
#!/bin/bash

#SBATCH --job-name=EOSI1
#SBATCH --time=02-00:00:00
#SBATCH --mem-per-cpu=5gb
#SBATCH --ntasks=30
#SBATCH --cpus-per-task=2
#SBATCH --output={location and name of the log file connected to your run}.log

module purge
ml boost openmpi
module list 

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# printing out the details of the job
out_dir={absolute path to the directory in which one wants the output to be written in}
phen_file_loc={absolute path to the .phen file which contains phenotype values}
bed_file_loc={absolute path to the .bed file}

bed_name={name of the bed file, ex. 'ukb22828_UKB_EST_v3_ldp08_fd_EOSI_train'}
phen_name={name of the file containing phenotypes, ex. 'ukb22828_UKB_EST_v3_ldp08_fd_EOSI_train'}

echo "bed_name = " ${bed_name} 
echo "phen_name = " ${phen_name} 


# Specifying the total number of markers in the model (Mt)
Mt=2174071 

vloc={absolute path to the folder that contains .exe file obtained from compiling the code in the previous step}

time mpirun -np 30 $vloc/main_real.exe --bed-file ${bed_file_loc}/${bed_name}.bed \
                                --phen-files ${phen_file_loc}/${phen_name}.phen \
                                --N 401452 \
                                --Mt ${Mt} \
                                --out-dir ${out_dir} \
                                --out-name x1_hat_EOSI_${bed_name}_G1 \
                                --iterations 35 \
                                --num-mix-comp 23 \
                                --CG-max-iter 100 \
                                --probs 9.700000000000e-01,1.500000357658e-02,7.500001788289e-03,3.750000894144e-03,1.875000447072e-03,9.375002235361e-04,4.687501117680e-04,2.343750558840e-04,1.171875279420e-04,5.859376397100e-05,2.929688198550e-05,1.464844099275e-05,7.324219246375e-06,3.662110873188e-06,1.831055186594e-06,9.155274682969e-07,4.577638591485e-07,2.288818795742e-07,1.144409522871e-07,5.722046364356e-08,2.861023182178e-08,1.430511841089e-08,7.152559205445e-09 \
                                --vars 0,0.0000001,0.0000002238,0.0000005,0.00000112,0.00000251,0.00000561,0.000012565,0.00002812,0.0000629,0.0001408448,0.0003152106,0.0007054413,0.001578778,0.001578778,0.003533305,0.007907536,0.01769706,0.03960603,0.0886383,0.1983725,0.4439577,0.9935773 \
                                --model linear \
                                --run-mode infere \
                                --store-pvals 0 \
                                --learn-vars 1 \
                                --rho 0.1
```

### Supported input options

Currently supported input options to the software:

| Input option | Description |
| --- | --- |
| `run-mode` | 'infere' / 'test' / 'both' |
| `bim-file` | filepath to .bim file including the .bim extension |
| `bed-file` | filepath to .bed file including the .bed extension |
| `bed-file-test` | filepath to .bed file reserved for testing purposes |
| `phen-files` | path to file containing phenotype of interest (only 1 phenotype supportet at the moment) |
| `phen-files-test` | path to phenotype file reserved for testing purposes |
| `cov-file` | filepath to .cov file including the .cov extension (covariates in a probit model) |
| `N` | number of individuals included in the inference process |
| `N-test` | number of individuals included in a testing dataset |
| `Mt-test` | total number of markers included in a testing dataset |
| `Mt` | total number of markers included in the infrence process |
| `out-dir` | output directory for the signal estimates |
| `out-name` | name of the output file |
| `iterations` | maximal number of iterations to be performed |
| `num-mix-comp` | number of gaussian mixture components used (including delta spike at zero) |
| `CG-max-iter` | maximal number of iteration used in conjugate gradient method for solving linear systems |
| `probs` | initial prior mixture coefficients (separated by comma, must sum up to 1) |
| `vars` | initial prior variances (separated by comma) |
| `rho` | initial value of damping factor |
| `EM-err-thr` | relative error threshold within expectation maximization |
| `EM-max-iter` | maximal number of iterations of expectation maximization procedure |
| `stop-criteria-thr` | relative error threshold within expectation maximization |
| `model` | regression model that describes a relationship between effect sizes and phenotypes ('linear' or 'bin_class') |
| `store-pvals` | indicates wheather or not the algorithm stores p-values from association tests of each of the markers |
| `test-iter-range` | indicates the iteration range for which R2 on a test set is calculated |
| `use_XXT_denoiser` | indicates whether or not a denoiser should be calculated based on formula with inversion of NxN matrix or not |
| `use_lmmse_damp` | indicates whether or not damping should be used in LMMSE step calculation |
| `h2` | heritability value used in simulations  |
| `CV` | number of causal variants used in simulations |
| `true_signal_file` | path to file containing true value of the signal |
| `alpha` | scaling factor applied in the normalization of a genotype matrix |
| `learn-vars` | indicates wheather or not prior variances are learnt |
| `C` | indicates the number of covariates in a probit model |
| `alpha-scale` | columns of genotype matrix are scaled with std^(-alpha-scale) |
| `gam1-init` | initial value of gam1 in the restart scenario |
| `gamw-init` | initial value of gamw in the restart scenario |
| `init-est` | indicates whether or not we initialze gVAMP with an estimate provided in estimate-file |
| `use-freeze` | indicates whether or not to freeze certain position in the inference process |
| `freeze-index-file` | a file containing 0/1 assigned to the indices that are being freezed in the inference process |
| `seed` | defines a seed for the gVAMP run (must be a non-negative integer) |

### Input formats

Given that there are many formats in which the input data can be stored we finish this subsection by precisely describing the format of the input files:
1. --bed-file requires an absolute path to genotype data stored in PLINK format (https://www.cog-genomics.org/plink/2.0/)
2. --phen-files requires an absolute path to a .phen file which does NOT contain header and has the following structure:

<div align="center">

| IID | FID | phenotypic_value | 
| --- | --- | --- | 
...

</div>

### Calculation of marker p-values using LOO or LOCO method

We provide an example of a SLURM script that runs gVAMP for the purpose of calculating marker p-values using Leave-One-Out (LOO) and/or Leave-One-Chromosome-Out (LOCO) method. The software calculates the p-values using LOO and/or LOCO method depending on the value of the _store_pvals_ parameter that is passed as an input option. If _store_pvals_ = 0 (default value), then the code runs both LOO and LOCO-based p-value calculations. If its value is set to 1, then only LOO is run and if it is set to 2, then only LOCO is run. The script is also available as [`examples/slurm/gvamp_pvals.sh`](examples/slurm/gvamp_pvals.sh):

```bash
#!/bin/bash
 
#SBATCH --job-name=run_VAMP_EOSI_217_pvals
#SBATCH --time=0-11:45:00
#SBATCH --mem-per-cpu 8gb
#SBATCH --ntasks 26
#SBATCH --cpus-per-task 2
#SBATCH --output=VAMP_EOSI_217_pvals.log

module purge
ml openmpi boost
module list 

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# printing out the details of the job
out_dir={absolute path to the directory in which one wants the output to be written in}
phen_file_loc={absolute path to the .phen file which contains phenotype values}
bed_file_loc={absolute path to the .bed file}

bed_name={name of the bed file, ex. 'ukb22828_UKB_EST_v3_ldp08_fd_EOSI_train'}
phen_name={name of the file containing phenotypes, ex. 'ukb22828_UKB_EST_v3_ldp08_fd_EOSI_train'}

echo "bed_name = " ${bed_name} 
echo "phen_name = " ${phen_name} 

# Specifying the total number of markers in the model (Mt)
Mt=2174071 

vloc={absolute path to the folder that contains .exe file obtained from compiling the code in the previous step}

time mpirun -np 26 $vloc/main_real.exe --bed-file  ${bed_file_loc}/${bed_name}.bed \
				--bim-file  ${bed_file_loc}/${bed_name}.bim \
                                --phen-files ${phen_file_loc}/${phen_name}.phen \
                                --Mt ${Mt} \
                                --N 401452 \
                                --estimate-file {absolute path to .bin estimate file} \
                                --run-mode pvals-calc \
                                --out-dir ${out_dir} \
                                --out-name EOSI_217_pvals_it22
```

### Obtaining out-of-sample prediction accuracy

We provide an example of a SLURM script that runs gVAMP for the purpose of calculating out-of-sample prediction accuracy. The script is also available as [`examples/slurm/gvamp_test.sh`](examples/slurm/gvamp_test.sh):

```bash
#!/bin/bash

#SBATCH --job-name=EOSIt
#SBATCH --time=0-03:20:00
#SBATCH --mem 20gb
#SBATCH --ntasks 2
#SBATCH --cpus-per-task 2
#SBATCH --output=VAMP_217_EOSI_test.log

module purge
ml boost openmpi
module list 

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# printing out the details of the job
out_dir={absolute path to the directory in which one wants the output to be written in}
phen_file_loc={absolute path to the .phen file which contains phenotype values}
bed_file_loc={absolute path to the .bed file}

bed_name={name of the bed file, ex. 'ukb22828_UKB_EST_v3_ldp08_fd_EOSI_test'}
phen_name={name of the file containing phenotypes, ex. 'ukb22828_UKB_EST_v3_ldp08_fd_EOSI_test'}

echo "bed_name = " ${bed_name} 
echo "phen_name = " ${phen_name} 

# Specifying the total number of markers in the model (Mt)
Mt=2174071 

vloc={absolute path to the folder that contains .exe file obtained from compiling the code in the previous step}

time mpirun -np 2 $vloc/main_real.exe --bed-file-test  ${bed_file_loc}/${bed_name}.bed \
                                --phen-files-test ${phen_loc}/${phen_name}.phen \
                                --N-test 15000 \
                                --Mt-test 2174071 \
				--test-iter-range 1,35 \
                                --estimate-file {absolute path to .bin estimate file} \
                                --run-mode test
```

## Running gVAMP on the DNAnexus platform

### Using a cloud workstation

An example of running gVAMP using cloud workstation on DNAnexus platform.
1. Prepare folder structure (modify `run_gvamp.sh` if using different naming)
```bash
mkdir mnt
mkdir mnt/output
```

2.  Download PLINK format bed, bim and phen file into workstation
```bash
cd mnt
#dx download ... 
cd ../
```

3. Clone gVAMP repository
```bash
git clone https://github.com/medical-genomics-group/gVAMP.git
```

4. Compile gVAMP executable
```bash
cd gVAMP
mpic++ apps/main_real.cpp src/vamp.cpp src/utilities.cpp src/data.cpp src/options.cpp -Iinclude -march=native -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG -o main_real.exe
cd ../
```

5. Copy `run_gvamp.sh` script and modify it, specifying the paths and input parameters
```bash
cp gVAMP/examples/dnanexus/run_gvamp.sh .
```

6. Run gVAMP in the background
```bash
bash run_gvamp.sh &
```

The example script [`examples/dnanexus/run_gvamp.sh`](examples/dnanexus/run_gvamp.sh) contains a full set of example input parameters.

### Using Docker

First, clone the repository to the local workspace:

```bash
git clone https://github.com/medical-genomics-group/gVAMP.git
```

Change the working directory:

```bash
cd gVAMP
```

Modify the [`examples/docker/run_gvamp.sh`](examples/docker/run_gvamp.sh) script (see below for a more detailed explanation) and set paths to your data. At run time, the data directory can be mounted to a specific location in the container.

Then, build the docker image (the build context is the `examples/docker` folder, which contains the `Dockerfile` and `run_gvamp.sh`):

```bash
docker build -t gvamp examples/docker
```

Finally, run the docker application in detached mode (`-d`). `-v` allows mounting local data to your container. Note that you can specify an arbitrary mounted directory instead of `/home/mnt`, but this has to be consistent with the paths specified in `run_gvamp.sh`.

```bash
docker run -d -v {local data directory}:/home/mnt gvamp:latest
```

By default, the output logs will show in `{local data directory}/output/gvamp.log`.

Here is the Dockerfile ([`examples/docker/Dockerfile`](examples/docker/Dockerfile)) that can be used for running gVAMP on DNAnexus:

```dockerfile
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
```

where `run_gvamp.sh` contains:

```bash
# Set data directory
DATA_DIR=/home/mnt
OUT_DIR=/home/mnt/output

# Create output folder in data directory.
mkdir ${OUT_DIR}

# Set parallelization according to available CPU resources
NUM_MPI_WORKERS=...
NUM_OMP_THREADS=...

export OMP_NUM_THREADS=${NUM_OMP_THREADS}
mpirun -np ${NUM_MPI_WORKERS} --allow-run-as-root main_real.exe \
	--model linear \
	--run-mode infere \
	--bim-file ${DATA_DIR}/... \
	--bed-file ${DATA_DIR}/... \
	--phen-files ${DATA_DIR}/... \
	--N ... \
	--Mt ... \
	--out-dir ${OUT_DIR}/ \
	--out-name ... \
	--iterations ... \
	--num-mix-comp ... \
	--probs ... \
	--vars ... \
	--rho ... \
> ${OUT_DIR}/gvamp.log
```

## License

This project is licensed under the MIT License; see the [LICENSE](LICENSE) file for details.
