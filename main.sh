#!/bin/bash

#SBATCH -n 4
#SBATCH --time=3:00:00
#SBATCH --mem=16G
#SBATCH -J Job0GalaxySSLBaseline
#SBATCH -o Job0GalaxySSLBaseline-%j.out
#SBATCH -e Job0GalaxySSLBaseline-%j.out
#SBATCH -n 1
export PYTHONUNBUFFERED=TRUE

python ~/data/hzheng29/galaxy_ssl/main.py