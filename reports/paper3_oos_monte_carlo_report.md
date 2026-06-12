# Paper 3 Half-Split OOS Monte Carlo

This report summarizes the 2,000-replication half-split out-of-sample diagnostic
for the Medicaid EWM case study.

Design:

- Empirical dataset: Paper 3 strict OHIE sample, `n = 10727`.
- Each replication randomly selects `5363` observations without replacement for policy selection.
- The remaining `5364` observations are used only for evaluation.
- The three rules reselect policies in each replication: sample analog, modified sample analog, and trade-off.
- Welfare, budget, infeasibility, and welfare loss are computed on the held-out evaluation half.

Run:

- Config: `configs/paper3_ohie_ewm_oos_2000.yaml`
- Output directory: `runs/paper3_ohie_ewm_oos_2000/`
- Summary CSV: `reports/thesis_exports/table_paper3_monte_carlo.csv`
- Backward-compatible copy: `reports/thesis_exports/table_paper3_monte_carlo_oos_2000.csv`
- LaTeX table fragment: `reports/thesis_exports/table_paper3_monte_carlo.tex`
- Data SHA256: `79825a1b7fee436deed9d25587cc7e13b6e6f6952033ff818572e249bcc268ab`

Results:

| Rule | Infeasible rate | Suboptimal rate | Avg welfare loss | Avg budget overrun | Modal thresholds |
|---|---:|---:|---:|---:|---|
| Sample analog | 0.0530 | 0.7535 | 0.1854 | -115.7 | 100 / 300 / 350 |
| Modified | 0.0075 | 0.8965 | 0.2765 | -228.6 | 100 / 300 / 100 |
| Trade-off | 0.4095 | 0.7440 | 0.1745 | -55.1 | 100 / 300 / 300 |

Interpretation:

- The sample-analog rule has a low but nonzero held-out infeasibility rate.
- The modified rule strongly reduces held-out budget violations, but with the largest welfare loss.
- The trade-off rule has the smallest welfare loss, but it often selects policies that are over budget on the held-out half.
- This is a split-sample diagnostic, not external validation for a new Medicaid population.
