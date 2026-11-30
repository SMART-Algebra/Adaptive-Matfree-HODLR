# Reproducing the numerical results of the paper

Every table, figure, and quoted number of Section 4 of the paper comes from
one of the scripts in this folder. Each script

- sets the problem, the parameters, and the random seeds of the paper
  (they are listed in the header of the script);
- writes its results as a CSV file, and figures if any, to `paper/output/`
  (the folder is created on the first run and is ignored by git);
- prints the results and a short comparison with the data of the paper,
  which are stored in `paper/reference/`.

## How to run

Start MATLAB in this folder and call a script by its name, or run all of them:

```matlab
cd paper
table5_hessian_block_size      % one script
run_all                        % all scripts, with a summary at the end
```

The scripts add the folders `methods/` and `problems/` to the path
themselves. Most scripts accept a struct that selects a part of the
experiment; for example `table2_schur2d_scaling(struct('sizes',2^13))` runs
the smallest size only, and `struct('output_dir',folder)` sends the output to
another folder. The header of each script lists its options.

## Paper item, script, output, run time

Table and figure numbers are those of the paper. The run times were measured
with MATLAB R2024a on a laptop with an Apple M2 Pro processor, using four
computational threads.

| Paper item | Script | Output in `paper/output/` | Run time |
| --- | --- | --- | --- |
| Table 2: 2D Poisson Schur complement, n = 2^13 to 2^16 | `table2_schur2d_scaling.m` | `table2_schur2d_scaling.csv` | 3 min |
| Table 3: 3D Poisson and convection-diffusion Schur complements | `table3_schur3d_two_operators.m` | `table3_schur3d_two_operators.csv` | 13 min |
| Table 4: adaptive peeling against prescribed ranks | `table4_fixed_rank.m` | `table4_fixed_rank.csv` | 10 min |
| Table 5: Hessian, block sizes 2, 4, 8, 16 at tolerance 1e-1; the contamination floors 0.115, 0.119, 0.025, 0.004 quoted in Section 4.2 | `table5_hessian_block_size.m` | `table5_hessian_block_size.csv` | 10 s |
| Table 6: ten runs with new random samples for the Hessian; appendix table of the arXiv version: the same for the Hessian and the 3D Poisson Schur complement | `table6_random_samples.m` | `table6_hessian_runs.csv`, `table6_schur_runs.csv` | 15 min |
| Figure 6, left: source and state of the Hessian test problem | `figure6_hessian_randqb.m` | `figure6_left_source_and_state.png` | 20 s (both panels) |
| Figure 6, right: adaptive peeling against adaptive randQB; the ranks `[128 64 64 64 64]` and `[160 96 96 64 64]` at tolerances 1e-6 and 1e-9 quoted in Section 4.2 | `figure6_hessian_randqb.m` | `figure6_right_randqb_comparison.csv`, `.eps`, `.png` | |
| Text: sufficient widths of the tests (46 to 56 for the Hessian; the width 32 is sufficient at 52 of the 56 tests of the Poisson runs) | `text_test_widths.m` | `text_test_widths.csv` | 3.5 min |
| Text: exact local errors of the accepted levels (156 of 158 at most the tolerance; the two exceptions at 1.19 and 1.11 times the tolerance, with floors 0.95 and 0.89 at the next level; 16 of 64, 2 of 71, and none of 80 accepted levels above the tolerance for b = 2, 4, 8) | `text_local_errors.m` | `text_local_errors_b32.csv`, `text_local_errors_small_blocks.csv` | 30 s |
| Everything | `run_all.m` | all of the above | 45 min |

The other numbers in the text of Section 4 are ratios of entries of these
tables: for example the audit errors between 0.76 and 0.99 times the
tolerance and the storage growth by a factor of 2.1 to 2.2 per doubling
(Table 2), the storage reduction of 17% to 45% by recompression and the 1.8
to 1.9 times as many matvecs of the general construction (Table 3), and the
errors 0.5% and 4.5% above the tolerance in two of the ten Hessian runs
(Table 6).

Figures 1 to 5 of the paper are schematic drawings, and Table 1 lists
notation; they involve no computation. The left panel of Figure 6 is drawn
from the same fields as in the paper, with a layout of its own.

## Comparison with the data of the paper

`paper/reference/` holds the CSV files of the runs that are reported in the
paper. Each script matches its rows with the reference rows and prints

- whether the depths, the rank lists, and the matvec counts are identical;
- for every error column, the largest relative difference to the reference.

With the fixed seeds, the ranks and matvec counts are expected to be
identical. The errors can differ in their last digits between machines,
MATLAB releases, and thread counts, because they depend on the rounding of
the linear algebra libraries. In our runs they agreed to at least eleven
digits; the reference file `text_test_widths.csv` stores six digits, so that
comparison shows differences of a few times 1e-6. A test whose error estimate
is very close to the tolerance could in principle be decided differently on
another machine; the script would then list the rows that differ.

The reference runs used MATLAB R2024a and four computational threads.

| Reference file | Content |
| --- | --- |
| `table2_schur2d_scaling.csv` | the runs of Table 2, and the size 2^12, which the paper omits |
| `table3_schur3d_two_operators.csv` | the runs of Table 3, and the Poisson problem with the general construction, which the paper does not report |
| `table4_fixed_rank.csv` | the runs of Table 4, and further rank schedules that the paper does not report |
| `table5_hessian_block_size.csv` | the runs of Table 5 (rows with `Policy` = `full` and `Tolerance` = 0.1), and runs with the rank cutoff (`half`) and at tolerance 1e-3 that the paper does not report |
| `table6_hessian_runs.csv` | the thirty Hessian runs; the ten per-run files were joined, with a column `Trial` added |
| `table6_schur_runs.csv` | the thirty Schur runs; the three files, one per tolerance, were joined |
| `figure6_right_randqb_comparison.csv` | the ten points of Figure 6, right |
| `text_test_widths.csv` | the stable-rank data of the 89 tests; rows of two files were joined |
| `text_local_errors_b32.csv` | level records of the thirty Hessian constructions with block size 32; the ten per-seed files were joined, with a column `Seed` added |
| `text_local_errors_small_blocks.csv` | level records of the thirty constructions with block sizes 2, 4, 8; selected columns of the original file, renamed to the column names of `text_local_errors_b32.csv` |

Apart from the joins and the renamed columns stated above, the files are
copies of the files that the tables of the paper were written from. Some hold
columns that the scripts do not use (timings and settings of the original
runs).

Column names in the CSV files:

- `Direct...` means without recompression, `Refined...` with recompression
  (`DirectRanks`, `RefinedRanks`, `ExactDirect`, `ExactRefined`, ...).
  `Exact...` is the relative Frobenius-norm error against the dense matrix,
  `Audit...` the error estimate on new random vectors.
- Matvec counts: `ActualConstructionColumns` (Table 2), `ForwardColumns` and
  `TransposeColumns` (Table 3; the paper reports their sum), `Columns`
  (Table 4), `MatVecs` (Table 5), `ConstructionColumns` (Table 6), `Matvecs`
  (Figure 6).
- Table 4, column `Schedule`: `direct` is adaptive peeling; `factor_1.0` is
  fixed-rank peeling with the accepted ranks; `constant_max` and
  `constant_mean` use one rank for all levels.
- `text_test_widths.csv`: one row per test; `k` is the number of columns
  under test, `passed` says whether this test accepted the level, `true_err`
  is the exact value of the error estimate, `srA` and `srD` are the stable
  ranks of the tested matrix and of its error, and `rho` is the smaller of
  the two. The sufficient width is `8*log(2*64/0.1)/rho`.
- `text_local_errors_*.csv`: one row per attempted level; `SketchError` is
  the error estimate of the last test, `ExactLocalError` its exact value, and
  `ContaminationFloor` the part of it that comes from the errors of the
  coarser levels.

## Random numbers

All runs are deterministic. Each script resets the generator (Mersenne
twister) with a fixed seed before every construction, or passes separate
streams with fixed seeds, and draws the samples for the recompression and for
the audit from further streams. The header of each script states its seeds.
The dense 4096-by-4096 matrices are formed only to compute exact errors and
the diagnostics of the two `text_*` scripts; every construction uses the
matrix-free operator.
