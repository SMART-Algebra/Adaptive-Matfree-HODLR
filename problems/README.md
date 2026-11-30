# Test problems

The four matrices of the paper, each available only through matvecs.
Create them by name:

```matlab
problem = create_problem('3d_Schur');          % defaults of the paper
problem = create_problem('2d_Schur', struct('nx',51,'ny',2^13));
```

| Name | Matrix | Size with the defaults | Folder |
| --- | --- | --- | --- |
| `2d_Schur` | Schur complement of the 2D Poisson problem on an `nx`-by-`ny` grid, middle grid line as separator | `ny` = 4096 | `Schur-Complement/` |
| `3d_Schur` | Schur complement of the 3D Poisson problem on an `nx`-by-`ny`-by-`nz` grid, middle plane as separator | `ny*nz` = 4096 | `Schur-Complement/` |
| `3d_ConvDiff_Schur` | the same for the convection-diffusion problem with Peclet number 0.5 (nonsymmetric) | 4096 | `Schur-Complement/` |
| `Hessian` | data-misfit Hessian of a source inversion for a 2D advection-diffusion-reaction equation, scaled by the Cholesky factor of the mass matrix | `(num_elements+1)^2` = 4096 | `Hessian/` |

Every problem is a struct with at least

- `matvec`: function handle, `matvec(X)` returns `A*X` for a block of vectors;
- `matvec_transpose`: function handle for `A'*X` (the same handle for the
  symmetric problems);
- `size`: the matrix size `N`.

The matrix is already in an ordering in which its off-diagonal blocks are
compressible. The separator of the 2D problem is a grid line in its natural
order. The separators of the 3D problems and the nodes of the Hessian are
ordered by kd-tree bisection (`kd_tree_permutation`,
`hessian_kd_tree_permutation`), with groups of at most 16 points by default;
`problem.permutation` holds the ordering. The headers of
`make_schur_operator`, `make_cd_schur_operator`, and `make_hessian_operator`
describe the discretizations, all options, and the other output fields.

The dense matrices are never formed here. The paper scripts form them, for
the 4096-by-4096 problems, only to compute exact errors.

## Adding a problem

1. Write a function that sets up your operator and returns a struct with the
   fields `matvec`, `matvec_transpose`, and `size`. The handles must accept an
   `N`-by-`k` block of vectors, which can be sparse (use `full(X)` if your
   solver needs a full array). Do the expensive setup, such as a sparse
   factorization, once in this function, so that every product reuses it.
2. Order the unknowns so that the blocks of contiguous indices interact
   through low numerical rank. For unknowns that belong to points, compute
   `perm = kd_tree_permutation(coords, 16)` and return the operator in the
   new order:

   ```matlab
   problem.matvec = @(X) apply_permuted_operator(matvec_natural, X, perm);
   problem.permutation = perm;
   ```

   `apply_permuted_operator` applies `A(perm,perm)` using only the handle of `A`.
3. Choose the size so that it is divisible by `2^L` for the depth `L` you
   want; the method splits every block into two halves of equal size.
4. Optionally add a case with the name of your problem to `create_problem.m`.
5. Check the operator on a small instance against an explicitly formed
   matrix, as `tests/test_schur_problems.m` and `tests/test_hessian_problem.m`
   do, and check that `matvec_transpose` is the transpose.

The method needs nothing else from a problem:

```matlab
problem = create_problem('my_problem');
[H, info] = adaptive_peeling(problem.matvec, 1e-6, problem.size, 32);
```
