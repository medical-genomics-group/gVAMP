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

