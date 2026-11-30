# Reference outputs for the peeling tests

`peeling_dense_baseline.mat` holds reference outputs for four small symmetric
test matrices (largest size 64): a low-rank update of a diagonal matrix, the
inverse of a 1D Laplacian, a case whose finest level is discarded, and a case
in which no level is accepted. For each case the file records the matrix, the
tolerance, the block size, the dense approximation, the ranks and the
acceptance of every attempted level, the number of matvecs, and the state of
the random number generator after the construction (seed 100).

The references were computed with an earlier implementation of the same
algorithm that formed dense level matrices. `tests/test_peeling_reference.m`
checks that the current implementation, which stores only low-rank factors and
dense leaves, draws the same random numbers, uses the same number of matvecs,
accepts the same ranks, and returns the same approximation up to rounding.
The fields `refined` and `refined_details` of the file are not used.
