# Introduction
This is the official implementation of **A Multimodal Label Forecasting Method for Aperiodic Visuo-Motor Time Series** and its extensive version on arXiv. This repository includes all the code you will need for reproducibility.

## Installation & Setup
```
git clone https://github.com/BoruiHe/EMP-Miemie
cd EMP-Miemie
conda env create -f env.yml
```
No conflicts have been detected until the end of 2025. Feel free to install dependencies with other tools if you are not a `Conda` user.

## Reproducing Paper Results
The code for reproducing main results are splited into two folders: Miemie, which is the one for our model and Egofalls, and Baselines, which is for other baselines.

### Train & test EMP
```
cd Miemie
python main.py --data RP --exp_tag EMP_R --pred_len 12
python main.py --data VP --exp_tag EMP_V --pred_len 30
```
The text following `--exp_tag` could be arbitrary because it is the name of the new folder where you can find the experimental results. Note that all models are tested on different prediction horizons (`--pred_len`). You need to modify it for reproducing all results. `RP` refers to the real dataset whereas `VP` refers to the simulated dataset (SimP). The code block shows the basic examples only. Feel free to explore the argument parser in main.py for more options.

### Train & test baselines
```
cd Baselines
python run.py --model Autoformer --data RP --exp_tag Autoformer_R --pred_len 12
python run.py --model Autoformer --data VP --exp_tag Autoformer_V --pred_len 30
```
You alwasys need to claim the exact baseline model name with `--model`. The code and explanation for most arguments in the `run.py` are consistent with the [`TSLib`](https://github.com/thuml/Time-Series-Library). You can also refer to `TSLib` and corresponding papers for detailede explanations for each argument.

### Data generation (for VP/SimP)
Create an empty folder named "VP" before run the following code.
```
data/
└──VP/
EMP-Miemie/
├── Baselines/
├── Miemie/
├── data_generation/
├── .gitignore
├── README.md
└── env.yml
```
Now, you can generate the dataset.
```
python data_generation/data_generation.py --number 2000 --base 1000
```
`--number` refers to the total number of episodes you want. If the generation process is terminated before completion, remove the incomplete episode and claim the exsiting episodes with `--base`. For exmaple, `--number 2000 --base 1000` means there are 1k exsiting episodes and generate anotehr 2k episodes, which means you will get 3k episodes.

## Copyright Notice

© 2026 IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media, including reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers or lists, or reuse of any copyrighted component of this work in other works.

This is the extended version of the accepted paper: 
**A Multimodal Label Forecasting Method for Aperiodic Visuo-Motor Time Series**, accepted for publication in *Proceedings of the 2026 International Conference on Machine Learning and Applications (ICMLA)*.

DOI: 10.1109/ICMLA69890.2026.00135
