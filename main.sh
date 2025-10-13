#!/bin/bash

#SBATCH -p gpu --gres=gpu:2
#SBATCH -n 4
#SBATCH -t 48:00:00
#SBATCH --mem=16G
#SBATCH -J Job0GalaxySSLBaseline
#SBATCH -o Job0GalaxySSLBaseline-%j.out
#SBATCH -e Job0GalaxySSLBaseline-%j.out

export PYTHONUNBUFFERED=TRUE

python ~/data/hzheng29/galaxy_ssl/main.py