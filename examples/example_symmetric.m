%EXAMPLE_SYMMETRIC HODLR approximation of a symmetric matrix given by a function handle.
%
% The matrix is A = E'*inv(T)*E, where T is a sparse 2D Laplacian and E selects
% the n grid points of one grid line. A is dense, symmetric, and is never
% formed: one product with A costs one sparse solve. The method needs only
% the function handle `matvec`.
%
% Run this script from any folder. It takes a few seconds.

run(fullfile(fileparts(mfilename('fullpath')),'..','setup_hodlr.m'));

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

fprintf('Matrix size %d, tolerance %.0e, block size %d\n',n,tol,b);
fprintf('  accepted levels           %d (leaves of size %d)\n',H.L_used,H.leaf_size);
fprintf('  ranks per level           %s\n',mat2str([H.levels.rank]));
fprintf('  ranks after recompression %s\n',mat2str([Hr.levels.rank]));
fprintf('  matvecs                   %d for the construction, 20 for the recompression, 20 for the audit\n', ...
    info.matvecs.total);
fprintf('  error estimate before recompression %.2e\n',rec.e0);
fprintf('  audit error after recompression     %.2e\n',audit_error);
fprintf('  storage                   %.2f MB, %.1f%% of one triangle of the dense matrix\n', ...
    storage.megabytes,storage.percent);
