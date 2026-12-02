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
