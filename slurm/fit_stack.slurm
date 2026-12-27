#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=1:00:00
#SBATCH --constraint=cpu
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=16
#SBATCH --qos=regular
#SBATCH --account=mp107b
#SBATCH --mail-type=begin,end,fail
#SBATCH --mail-user=haridas@sas.upenn.edu

OMP_NUM_THREADS=16
OMP_PLACES=cores
OMP_PROC_BIND=close
srun -n 8 -c 16 --cpu-bind=cores --distribution=block:block python fit_stacked_map.py configs/make_source_map/nersc_atm.yaml -o
python fit_stacked_map.py configs/make_source_map/nersc_atm.yaml --summary
