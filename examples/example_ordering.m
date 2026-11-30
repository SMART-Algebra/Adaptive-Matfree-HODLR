%EXAMPLE_ORDERING The ordering of the unknowns, and exact checks on a small matrix.
%
% The method splits the index range 1:N into contiguous halves, quarters,
% and so on. The off-diagonal blocks of this partition must have low
% numerical rank, so the unknowns have to be ordered first. For unknowns
% that belong to points in space, a kd-tree ordering groups nearby points.
% This example uses a kernel matrix on random points in the unit square:
%   1. in the given (random) ordering almost nothing can be compressed;
%   2. in the kd-tree ordering the method finds a compact approximation.
% The matrix is small and is formed here, so the exact error can be compared
% with the audit error. The method itself uses only the function handles.
%
% Run this script from any folder. It takes a few seconds.

run(fullfile(fileparts(mfilename('fullpath')),'..','setup_hodlr.m'));

%% A symmetric kernel matrix on random points
N = 1024;
points_stream = RandStream('mt19937ar','Seed',3);
points = rand(points_stream,N,2);
distance = sqrt((points(:,1)-points(:,1)').^2 + (points(:,2)-points(:,2)').^2);
A = exp(-distance/0.3);
matvec = @(X) A*X;

tol = 1e-2;
b   = 16;

%% 1. The given ordering
rng(1);
[H_given,info_given] = adaptive_peeling(matvec,tol,N,b);

%% 2. The kd-tree ordering
% perm lists the unknowns in the new order. The reordered matrix is
% A(perm,perm), and its products need only the original handle.
perm = kd_tree_permutation(points,16);
matvec_ordered = @(X) apply_permuted_operator(matvec,X,perm);
rng(1);
[H,info] = adaptive_peeling(matvec_ordered,tol,N,b);
X = randn(N,20);
Hr = recompress_peeling(H,X,matvec_ordered(X),tol);

%% Apply the approximation in the original ordering
% H approximates A(perm,perm), so A*x is approximated by permuting x,
% applying H, and permuting back.
Xo = randn(N,20);                             % vectors in the original ordering
Yo = zeros(N,20);
Yo(perm,:) = apply_peeling_approximation(Hr,Xo(perm,:));
apply_error = norm(A*Xo-Yo,'fro')/norm(A*Xo,'fro');

%% Audit error (matvecs only) and exact error (needs the matrix)
Xa  = randn(N,20);
AXa = matvec_ordered(Xa);
audit_error = norm(AXa-apply_peeling_approximation(Hr,Xa),'fro')/norm(AXa,'fro');
A_ordered = A(perm,perm);
exact_error = norm(A_ordered-materialize_peeling_approximation(Hr),'fro')/norm(A_ordered,'fro');

storage_given = peeling_storage(H_given);
storage = peeling_storage(Hr);

fprintf('Matrix size %d, tolerance %.0e, block size %d\n',N,tol,b);
fprintf('  given ordering:   %d level(s), ranks %s, leaves of size %d, %d matvecs, storage %.0f%%\n', ...
    H_given.L_used,mat2str([H_given.levels.rank]),H_given.leaf_size, ...
    info_given.matvecs.total,storage_given.percent);
fprintf('  kd-tree ordering: %d level(s), ranks %s, leaves of size %d, %d matvecs\n', ...
    H.L_used,mat2str([H.levels.rank]),H.leaf_size,info.matvecs.total);
fprintf('  after recompression: ranks %s, storage %.0f%% of one triangle of the dense matrix\n', ...
    mat2str([Hr.levels.rank]),storage.percent);
fprintf('  audit error %.2e, exact error %.2e\n',audit_error,exact_error);
fprintf('  error of 20 products in the original ordering %.2e\n',apply_error);
