# Metaheuristic Feature Selection

Implementation of metaheuristic algorithms for feature selection in supervised classification. Written in Python using NumPy, Pandas, and scikit-learn.

## About the Project

High-dimensional datasets often contain redundant or noisy features that slow down training and reduce generalization performance. Here, feature selection is treated as a binary optimization problem where each candidate subset is represented by a binary mask x in {0, 1}^d over d features.

All optimization algorithms were implemented from scratch and evaluated using cross-validation accuracy and feature reduction rate across three datasets of varying dimensionality.

## Algorithms

* **Genetic Algorithm (`GA`)** – Single-objective evolutionary search with tournament, rank, and roulette wheel selection, single-point crossover, elitism, linearly decaying mutation rate, and early stopping.
* **NSGA-II** – Multi-objective evolutionary optimization using fast non-dominated sorting and crowding distance to find a Pareto front of trade-offs between classification accuracy and feature subset size.
* **Binary Particle Swarm Optimization (`BPSO`)** –Discrete swarm optimization with a V-shaped transfer function T(v) = |v| / (1 + |v|), linearly decreasing inertia weight (1.1 -> 0.4), and velocity clamping to [-4, 4].
* **Simulated Annealing Extended (`SAE`)** – Local trajectory search with linear, geometric, and logarithmic cooling schedules, randomized feature traversal per iteration, and stagnation patience.
* **Hybrid Methods (`GA + SAE`, `BPSO + SAE`)** – Two-stage approach where the best subset found by `GA` or `BPSO` is passed to `SAE` for local refinement.

For single-objective methods, fitness is computed with alpha = 0.5:

Fitness = alpha * Accuracy_CV + (1 - alpha) * (1 - |S| / d)

`NSGA-II` optimizes cross-validation accuracy and selected feature ratio simultaneously without fixed weights. Fitness evaluations are cached in memory to avoid re-evaluating identical feature subsets.

## Experimental Results

### Ionosphere (34 features, Random Forest)

| Method | Selected Features | Feature Ratio | Train Acc (CV) | Test Acc |
| :--- | :---: | :---: | :---: | :---: |
| All features (baseline) | 34 | 100.00% | 0.9143 | 0.9245 |
| NSGA-II (`pareto[0]`) | 2 | 5.88% | 0.8490 | 0.8019 |
| GA | 3 | 8.82% | 0.8735 | 0.8396 |
| GA + SAE | 3 | 8.82% | 0.8898 | 0.8679 |
| BPSO | 3 | 8.82% | 0.8776 | 0.8585 |
| BPSO + SAE | 3 | 8.82% | 0.8735 | 0.8585 |
| SAE | 4 | 11.76% | 0.9143 | 0.8962 |

*Note: The full Pareto front found by NSGA-II on Ionosphere spans 1 to 5 features (CV accuracy between 0.8327 and 0.9551).*

### Oral Toxicity (1,024 features, KNN)

| Method | Selected Features | Feature Ratio | Train Acc (CV) | Test Acc |
| :--- | :---: | :---: | :---: | :---: |
| All features (baseline) | 1024 | 100.00% | 0.9310 | 0.9314 |
| NSGA-II (`pareto[0]`) | 54 | 5.27% | 0.9258 | 0.9233 |
| GA | 304 | 29.69% | 0.9312 | 0.9274 |
| GA + SAE | 300 | 29.30% | 0.9312 | 0.9251 |
| BPSO | 426 | 41.60% | 0.9328 | 0.9311 |
| BPSO + SAE | 413 | 40.33% | 0.9335 | 0.9288 |
| SAE | 488 | 47.66% | 0.9310 | 0.9318 |

*Note: NSGA-II returned 12 non-dominated solutions ranging from 38 to 161 features (CV accuracy between 0.9183 and 0.9371).*

### Breast Cancer (30 features, KNN)

| Method | Selected Features | Feature Ratio | Train Acc (CV) | Test Acc |
| :--- | :---: | :---: | :---: | :---: |
| All features (baseline) | 30 | 100.00% | 0.9623 | 0.9591 |
| NSGA-II (`pareto[2]`) | 2 | 6.67% | 0.9622 | 0.9357 |
| GA | 2 | 6.67% | 0.9622 | 0.9357 |
| GA + SAE | 2 | 6.67% | 0.9622 | 0.9357 |
| BPSO | 4 | 13.33% | 0.9498 | 0.9240 |
| BPSO + SAE | 4 | 13.33% | 0.9498 | 0.9240 |
| SAE | 5 | 16.67% | 0.9246 | 0.9240 |

*Note: NSGA-II returned 4 non-dominated solutions with 1, 2, 3, and 11 features (CV accuracy between 0.9196 and 0.9774).*

## Plots

### NSGA-II Pareto Fronts

| Ionosphere | Oral Toxicity | Breast Cancer |
| :---: | :---: | :---: |
| ![Ionosphere NSGA-II](images/ds1_NSGA2_fronts.png) | ![Oral Toxicity NSGA-II](images/ds2_NSGA2_fronts.png) | ![Breast Cancer NSGA-II](images/ds3_NSGA2_fronts.png) |

### Convergence Curves (GA & BPSO)

| Dataset | Genetic Algorithm (GA) | Binary PSO (BPSO) |
| :--- | :---: | :---: |
| Ionosphere | ![Ionosphere GA](images/ds1_GA_fc.png) | ![Ionosphere BPSO](images/ds1_BPSO_fc.png) |
| Oral Toxicity | ![Oral Toxicity GA](images/ds2_GA_fc.png) | ![Oral Toxicity BPSO](images/ds2_BPSO_fc.png) |
| Breast Cancer | ![Breast Cancer GA](images/ds3_GA_fc.png) | ![Breast Cancer BPSO](images/ds3_BPSO_fc.png) |

## Repository Structure

```text
├── src/
│   ├── main.ipynb                 # Main experiment runner, evaluation and plotting
│   ├── genetic_algorithm.ipynb    # Genetic Algorithm implementation
│   ├── NSGA2.ipynb                # NSGA-II implementation
│   ├── BPSO.ipynb                 # Binary PSO implementation
│   ├── simulated_annealing.ipynb  # Simulated Annealing implementation
│   ├── evaluators/
│   │   ├── knn_evaluator.py       # KNN evaluation
│   │   ├── random_forest_evaluator.py # Random Forest evaluation
│   │   └── svc_evaluator.py       # SVC evaluation
│   └── read_data/                 # Dataset loading and preprocessing utilities
├── datasets/                      # Train and test CSV splits
├── images/                        # Generated plots
└── documentation.pdf              # Project documentation (in Serbian)
```

