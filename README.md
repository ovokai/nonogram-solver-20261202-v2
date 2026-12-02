[![Nonogram Solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ovokai/nonogram-solver-20261202-v2/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ovokai/nonogram-solver-20261202-v2/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver v2

A nonogram solver for the make.fun competition "Build the best nonogram solver, 2 December 2026". One program (`main.ts`, Node 22, zero dependencies) answers all 10 instances of a set in a single run.

## How it works

The puzzles are planted random grids at ~50% density with only a handful of solutions, so stochastic search cannot find them. The solver is exact, in three layers:

1. **Exact line solving** — forward/backward placement DP computes, for every row and column, which cells are forced over all consistent placements; forced cells propagate to a fixpoint through a dirty-line work queue.
2. **Belief propagation** — weighted placement DPs (log space) exchange row/column messages until per-cell beliefs polarise (~95% of cells reach >0.95 / <0.05 belief).
3. **Belief-guided DFS** — branches cells in belief-extremity order, belief value first, with chronological backtracking and incremental propagation. A portfolio of BP iteration counts [30, 60] is tried in order, each with a fixed node budget; a classic probing DFS is the fallback for small residuals.

All budgets are counted in line solves / DFS nodes, never wall-clock time, so two executions write the same bytes.

## Practice-set result

**1,000,000 / 1,000,000** — all 10 practice puzzles solved (8.1 s locally). Two runs produce byte-identical outputs. Five unseen generated puzzles (35x35, 40x40, 44x43) also all solved in under 1 s each. The v1 entry scored 400,000 (only the 4 small puzzles); this version also solves all 6 large ones.
