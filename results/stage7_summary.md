
### reward_structure

| Setting | Optimal (of 10) | Mean converge episode | Train steps (last 100) | Train success (last 100) |
|---|---|---|---|---|
| baseline (goal 10, step -1, wall -5) | 10 | 73 | 14.7 | 1.00 |
| no step penalty (0) | 10 | 32 | 14.7 | 1.00 |
| small step penalty (-0.1) | 10 | 46 | 14.7 | 1.00 |
| no wall penalty (0) | 0 | nan | 100.0 | 0.00 |
| huge wall penalty (-20) | 10 | 72 | 14.7 | 1.00 |
| big goal reward (100) | 10 | 45 | 14.6 | 1.00 |

### learning_rate_alpha

| Setting | Optimal (of 10) | Mean converge episode | Train steps (last 100) | Train success (last 100) |
|---|---|---|---|---|
| alpha 0.01 | 10 | 1144 | 14.7 | 1.00 |
| alpha 0.1 (baseline) | 10 | 73 | 14.7 | 1.00 |
| alpha 0.5 | 10 | 30 | 14.7 | 1.00 |
| alpha 1.0 | 10 | 27 | 14.8 | 1.00 |

### discount_gamma

| Setting | Optimal (of 10) | Mean converge episode | Train steps (last 100) | Train success (last 100) |
|---|---|---|---|---|
| gamma 0.0 | 0 | nan | 89.3 | 0.31 |
| gamma 0.5 | 10 | 165 | 14.7 | 1.00 |
| gamma 0.9 | 10 | 74 | 14.7 | 1.00 |
| gamma 0.95 (baseline) | 10 | 73 | 14.7 | 1.00 |
| gamma 0.99 | 10 | 74 | 14.7 | 1.00 |

### exploration_decay

| Setting | Optimal (of 10) | Mean converge episode | Train steps (last 100) | Train success (last 100) |
|---|---|---|---|---|
| decay 0.90 | 10 | 113 | 14.7 | 1.00 |
| decay 0.99 | 10 | 102 | 14.7 | 1.00 |
| decay 0.995 (baseline) | 10 | 73 | 14.7 | 1.00 |
| decay 0.999 | 10 | 90 | 18.2 | 1.00 |
| decay 1.0 (never) | 10 | 143 | 97.4 | 0.10 |