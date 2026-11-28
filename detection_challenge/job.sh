#!/bin/bash
##----------------------- Start job description -----------------------
#SBATCH --job-name=marco_job
#SBATCH --partition=standard-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
##------------------------ End job description ------------------------
##-------------------------- Start execution --------------------------
module load TensorFlow/2.15.1-foss-2023a-CUDA-12.1.1 Jupyter-bundle/20230823-GCCcore-12.3.0 SciPy-bundle/2023.07-gfbf-2023a matplotlib/3.7.2-gfbf-2023a rasterio/1.3.9-foss-2023a scikit-learn/1.4.2-gfbf-2023a

srun jupyter nbconvert --execute --to notebook --inplace ffnn_experiment_06.ipynb
##--------------------------- End execution ---------------------------