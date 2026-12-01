# Adaptive matrix-free HODLR approximation

MATLAB code for the paper

> H. Bhatt, A. Alexanderian, and C. Chen,
> *Adaptive Matrix-Free HODLR Approximation with Global Error Control*,
> [arXiv:2611.40382](https://arxiv.org/abs/2611.40382), 2026.

The code builds a hierarchically off-diagonal low-rank (HODLR) approximation
of a matrix that is available only through matrix-vector products (matvecs).
The user gives a relative tolerance. The ranks are found by the algorithm.

The repository has two uses:

- run the method on your own matrix (this page and `examples/`);
- reproduce every numerical result of the paper (`paper/README.md`).

## What the method does

An HODLR approximation splits the matrix into two diagonal blocks and two
off-diagonal blocks, stores the off-diagonal blocks as low-rank products, and
repeats the splitting on the diagonal blocks. The method, *adaptive peeling*,
compresses the off-diagonal blocks one level at a time, from the two largest
blocks to the smallest. At each level it enlarges the low-rank bases by `b`
columns at a time. After each enlargement it estimates the relative error on
`b` new random vectors, and it accepts the level when the estimate is at most
the tolerance. It then subtracts the accepted level and continues with the
next one. At the end it recovers the small dense diagonal blocks (the leaves).
An optional recompression step removes the columns that the tolerance does
not need.

When it applies:

- You can compute `A*X` for a block of vectors `X`. For a nonsymmetric matrix
  you also need `A'*X`. Single entries of `A` are not needed.
- The off-diagonal blocks have low numerical rank **in the ordering that you
  provide**. Level `l` splits the indices `1:N` into `2^l` contiguous blocks
  of equal size. If your unknowns are in another order, pass a permuted
  operator; `examples/example_ordering.m` shows how, with a kd-tree ordering
  of points (`kd_tree_permutation` and `apply_permuted_operator` in
  `problems/Schur-Complement/`).
- `N` is divisible by `2^L` for the depth `L` you want. The code does not pad.

## Requirements

- MATLAB. The code was tested with R2024a (Update 3) on macOS with Apple
  silicon. It uses only base MATLAB: no toolbox is needed. Other releases and
  GNU Octave were not tested.
- No other software and no data files.

## Setup

Clone the repository, start MATLAB in its root folder, and run

```matlab
setup_hodlr
```

This adds `methods/` and `problems/` to the path for the current session.
Nothing is saved or downloaded. The examples and the paper scripts set the
path themselves.

## A first example

The following lines are the main part of `examples/example_symmetric.m`.
The matrix is `A = E'*inv(T)*E`: the inverse of a sparse 2D Laplacian `T`,
restricted to the `n` points of one grid line. `A` is dense and is never
formed. One product with `A` costs one sparse solve.

```matlab
%% The matrix, as a function handle
n  = 2048;                                    % size of A (grid points on the line)
nx = 31;                                      % grid lines across
T1 = @(m) spdiags(ones(m,1)*[-1 2 -1],-1:1,m,m);
T  = kron(T1(nx),speye(n)) + kron(speye(nx),T1(n));
on_line = (nx-1)/2*n + (1:n);                 % unknowns of the middle grid line
E = sparse(on_line,1:n,1,nx*n,n);             % extends a vector on the line by zero
factors = decomposition(T,'chol');            % computed once, reused by every product
matvec  = @(X) E'*(factors\(E*X));            % A*X without forming A

%% Construction: the user gives a tolerance, not ranks
tol = 1e-6;                                   % relative tolerance
b   = 16;                                     % block size: columns per increment and per test
rng(1);                                       % the method draws from the global random stream
[H,info] = adaptive_peeling(matvec,tol,n,b);

%% Recompression (recommended): removes the columns that the tolerance does not need
X = randn(n,20);                              % new random vectors, 20 more matvecs
[Hr,rec] = recompress_peeling(H,X,matvec(X),tol);

%% Apply the approximation to vectors
x = randn(n,1);
y = apply_peeling_approximation(Hr,x);        % y is approximately A*x

%% Audit: error estimate on random vectors that were not used before
Xa  = randn(n,20);                            % 20 more matvecs
AXa = matvec(Xa);
audit_error = norm(AXa-apply_peeling_approximation(Hr,Xa),'fro')/norm(AXa,'fro');

%% Storage
storage = peeling_storage(Hr);
```

The script prints

```text
Matrix size 2048, tolerance 1e-06, block size 16
  accepted levels           6 (leaves of size 32)
  ranks per level           [16 16 16 16 16 16]
  ranks after recompression [4 4 4 4 5 5]
  matvecs                   320 for the construction, 20 for the recompression, 20 for the audit
  error estimate before recompression 7.12e-16
  audit error after recompression     9.14e-07
  storage                   0.70 MB, 4.2% of one triangle of the dense matrix
```

The dense matrix would need 2048 matvecs and 32 MB. The examples:

| Script | Shows |
| --- | --- |
| `examples/example_symmetric.m` | a symmetric matrix given by a function handle |
| `examples/example_nonsymmetric.m` | a nonsymmetric matrix, with handles for `A*X` and `A'*X` |
| `examples/example_ordering.m` | why the ordering matters, how to use a permutation, and an exact error check on a small matrix |
| `examples/example_solve.m` | solving a linear system with the factorized approximation, directly and as a preconditioner |

## Main functions

All functions are in `methods/`. Each has a full description in its header
(`help adaptive_peeling`).

| Function | Purpose |
| --- | --- |
| `adaptive_peeling` | construction for a symmetric matrix |
| `adaptive_peeling_general` | construction for a general matrix, from `A*X` and `A'*X` |
| `recompress_peeling`, `recompress_peeling_general` | reduce the ranks after the construction |
| `apply_peeling_approximation`, `apply_peeling_approximation_general` | apply the approximation (or its transpose) to vectors |
| `peeling_storage` | count the stored entries |
| `factorize_HODLR`, `solve_HODLR` | factorize the approximation and solve linear systems with it |
| `materialize_peeling_approximation`, `..._general` | dense matrix of the approximation, for checks on small problems |
| `fixed_rank_peeling` | peeling with prescribed ranks and no tests (baseline of the paper) |
| `adaptive_randqb` | adaptive low-rank approximation of a whole matrix (comparison in the paper) |

### `[H, info] = adaptive_peeling(matvec, tol, N, blocksize, opts)`

For a real symmetric matrix.

| Input | Meaning |
| --- | --- |
| `matvec` | function handle; `matvec(X)` returns `A*X` for an `N`-by-`k` block `X` with `k <= blocksize`. During the recovery of the diagonal blocks `X` is a sparse matrix; call `full(X)` in your handle if your code needs a full array. |
| `tol` | relative tolerance of every test, between 0 and 1 |
| `N` | matrix size |
| `blocksize` | the block size `b`: columns added per enlargement, and number of random vectors in every test |
| `opts` | optional struct, see below |

| Option | Default | Meaning |
| --- | --- | --- |
| `max_levels` | `Inf` | intended depth. By default the levels are attempted while the blocks have at least `blocksize` rows. |
| `rank_cutoff` | `true` | A level whose rank reaches half the block size is the last level: one more test accepts or discards it. `false` lifts this cutoff: a basis grows for as long as another increment fits in the block. |
| `max_leaf_size` | `1024` | The routine stops with an error if the dense leaves would be larger. Raise it to allow larger leaves. |
| `symmetrize_leaves` | `true` | replace each recovered leaf `D` by `(D+D')/2` |
| `construction_stream`, `recovery_stream` | `[]` | `RandStream` objects for the Gaussian samples and for the Rademacher probes. Empty means the global stream. |
| `level_observer` | `[]` | diagnostic hook called once per attempted level (used by the paper scripts) |

| Output | Meaning |
| --- | --- |
| `H.levels(l)` | factors of level `l`, coarsest first. For a sibling pair with index sets `I` (left) and `J` (right), `A(I,J)` is approximated by `fullQ(I,:)*fullHQ(J,:)'`, and `A(J,I)` by its transpose. `H.levels(l).rank` is the number of columns. |
| `H.diagonal_blocks` | cell array of the dense leaves |
| `H.L_used`, `H.leaf_size` | number of accepted levels `L`, and leaf size `N/2^L` |
| `info.levels` | one record per attempted level: `level`, `rank`, `error_estimate`, `accepted`, `stop_reason` |
| `info.matvecs` | columns passed to `matvec`: `construction`, `recovery`, `total` |
| `info.accepted_depth`, `info.intended_depth` | accepted levels, and levels that the options allow |

Notes on the parameters:

- **Tolerance.** Every level is tested against the same `tol`. See the next
  section for what this implies for the whole matrix.
- **Block size.** `b` is both the rank increment and the width of the tests.
  A larger `b` makes the tests more reliable and the ranks coarser; the
  recompression removes the surplus columns. The paper uses `b = 32` for
  matrices of size 4096 with ranks up to a few hundred, and `b = 8` for a
  problem whose ranks after recompression are at most 10.
- **Leaf size.** It is not an input. The leaves have size `N/2^L` for the
  accepted depth `L`. With the default options, `L` is at most the largest
  depth whose blocks have at least `b` rows, so the leaves have at least `b`
  rows. The construction can stop earlier (see below), and then the leaves
  are larger.
- **Matvecs.** If no level is discarded, the construction uses
  `2*sum(ranks) + L*b + leaf_size` matvecs.
- **Random numbers.** Call `rng(seed)` before the routine to repeat a run, or
  pass streams.

### `[H, info] = adaptive_peeling_general(matvec, matvec_t, tol, N, blocksize, opts)`

For a general matrix. `matvec_t(X)` returns `A'*X`. Both directed blocks of
every sibling pair are sampled and stored, so an enlargement costs four block
products where the symmetric routine needs two. Options: `max_levels`,
`rank_cutoff`, `max_leaf_size` as above, and `cutoff_fraction` (default `1/4`):
the rank cutoff as a fraction of the block size. `info.matvecs` has the fields
`forward`, `transpose`, and `total`. Apply the result with
`apply_peeling_approximation_general(H, X)` and
`apply_peeling_approximation_general(H, X, 'transpose')`.

### `[Hr, rec] = recompress_peeling(H, X, AX, tol)`

Recompression truncates the stored blocks by their singular values. `X` is an
`N`-by-`k` Gaussian matrix that was not used in the construction, and
`AX = A*X` (`k` more matvecs; the paper uses `k = 20`). The sample gives the
error estimate `rec.e0` of the constructed approximation. The routine then
lowers the ranks, level by level, for as long as the discarded part stays
within the budget `(tol^2 - e0^2)*||H||_F^2`. All blocks of a level keep the
same rank. The leaves are not changed. `rec.ranks_before` and
`rec.ranks_after` list the ranks. Use `recompress_peeling_general` for the
general format.

### Applying, checking, and counting storage

- **Apply.** `Y = apply_peeling_approximation(H, X)` returns the product of
  the approximation with a block of vectors. It uses the stored factors and
  leaves only.
- **Audit error.** Draw a Gaussian matrix `Xa` that was used neither in the
  construction nor in the recompression, and compute

  ```matlab
  AXa = matvec(Xa);
  audit_error = norm(AXa-apply_peeling_approximation(H,Xa),'fro')/norm(AXa,'fro');
  ```

  This costs one matvec per column of `Xa` and estimates the relative
  Frobenius-norm error of the whole approximation.
- **Exact error.** For a small matrix that you can form,
  `materialize_peeling_approximation(H)` returns the dense approximation.
- **Storage.** `peeling_storage(H)` counts the entries that determine the
  approximation. For the symmetric format a level of rank `r` holds `N*r`
  entries and each leaf holds one triangle, `N*(s+1)/2` entries in total for
  leaf size `s`; the count is compared with `N^2/2`, one triangle of the dense
  matrix. For the general format a level holds `2*N*r` entries and the leaves
  `N*s`, compared with `N^2`. The fields `entries`, `percent`, and `megabytes`
  (8 bytes per entry) report the count. The MATLAB structure itself uses more
  memory than this count, because it stores each factor as a full `N`-by-`r`
  array.

### Solving linear systems

```matlab
F = factorize_HODLR(H);                       % symmetric or general format
x = solve_HODLR(F, rhs);                      % solves H*x = rhs
```

The factorization uses the stored factors and leaves only, and no matvec. It
is the recursive solver for HODLR matrices of Ambikasaran and Darve
(J. Sci. Comput. 57, 2013), based on the Sherman-Morrison-Woodbury formula:
an LU factorization of every leaf and one small dense system for every
sibling pair. For ranks at most `r` it costs `O(r^2 N log^2 N)` operations,
and each right-hand side costs `O(r N log N)`. This solver is an addition to
the code; the paper does not use it.

- **The solution is that of the approximation.** `x` solves `H*x = rhs`. Its
  residual with the original matrix grows with the tolerance and with the
  condition number of the matrix. Check it with one matvec:
  `norm(matvec(x)-rhs)/norm(rhs)`.
- **Preconditioner.** An approximation at a loose tolerance has low ranks and
  is often a good preconditioner. Pass `@(r) solve_HODLR(F, r)` to `pcg` or
  `gmres`. In `examples/example_solve.m`, an approximation at tolerance
  `1e-2` lowers the number of conjugate gradient iterations from 92 to 7.
- **Limits.** The factorization does not pivot between blocks. It needs every
  diagonal block of `H`, at every level, to be nonsingular, and it loses
  accuracy when one of them is ill-conditioned. When `H` is symmetric positive
  definite, every diagonal block is nonsingular and has a condition number
  no larger than that of `H`. `F.rcond_min` is the smallest reciprocal
  condition estimate that the factorization met, and a warning is issued when
  it is below machine precision.

## What the tolerance guarantees, and its limits

The paper proves the following. If every test uses enough random vectors,
then with high probability the returned approximation `H` satisfies
`||A - H||_F <= C*tol*||A||_F`, where the constant `C` does not depend on the
matrix size. The errors of the large blocks enter the samples of the smaller
blocks, but each test measures them together with the new error, so they do
not accumulate. In the experiments of the paper, for tolerances from `1e-1`
to `1e-14`, the error was below the tolerance before recompression.

Limits:

- **The tests are sampled.** The number of random vectors per test is the
  block size `b`. The number that the theory requires can be larger than a
  practical `b`, and a small `b` can accept a level whose error is above the
  tolerance. In the paper, this happened at 16 of 64 accepted levels with
  `b = 2` and at none of 80 with `b = 8`, at tolerance `1e-1`.
- **The bound is on the error, not on the cost.** Errors inherited from the
  larger blocks can raise the ranks of the smaller blocks, or make a level
  fail its test. The construction then stops before the finest level and
  returns larger dense leaves. This happens most easily at loose tolerances
  with a small block size, and at tight tolerances, where the ranks reach the
  rank cutoff. The result is still accurate, but it needs more storage and
  more matvecs. If no level is accepted, the result is one dense `N`-by-`N`
  leaf (with a warning), or an error if `N` exceeds `max_leaf_size`.
- **Recompression uses an estimate.** Its budget is a practical rule. In the
  paper the exact error after recompression was at most 1.05 times the
  tolerance. Use an audit to check your result.

## Reproducing the paper

`paper/README.md` lists every table, figure, and quoted number of the paper
with the script that computes it, its output file, and its run time. Each
script compares its results with the data of the paper in `paper/reference/`.
To run everything (about 45 minutes on a laptop):

```matlab
cd paper
run_all
```

## Adding a test problem

The test problems of the paper are in `problems/`; `problems/README.md`
describes them and explains how to add one. In short: write a function that
returns a struct with the fields `matvec`, `matvec_transpose`, and `size`,
with the unknowns in an ordering in which the off-diagonal blocks are
compressible.

## Tests

```matlab
setup_hodlr
results = runtests('tests');
assertSuccess(results);
```

The tests take less than a minute. They cover the construction (symmetric
and general), termination, recompression, storage, the factorization and
solve, the test problems, the examples, and short versions of two paper
scripts.

## Citation

If you use this code, please cite the paper,
[arXiv:2611.40382](https://arxiv.org/abs/2611.40382); see [CITATION.bib](CITATION.bib).

## License

MIT; see [LICENSE](LICENSE).
