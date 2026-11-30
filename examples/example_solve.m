%EXAMPLE_SOLVE Solve a linear system with the HODLR approximation.
%
% The matrix is that of EXAMPLE_SYMMETRIC: A = E'*inv(T)*E, where T is a
% sparse 2D Laplacian and E selects the n grid points of one grid line. A is
% dense, symmetric positive definite, and is never formed.
%
% The script shows two uses of the factorized approximation:
%   1. as a direct solver, with an approximation at a tight tolerance;
%   2. as a preconditioner for the conjugate gradient method, with an
%      approximation at a loose tolerance.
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

%% A right-hand side with a known solution
rng(1);                                       % the method draws from the global random stream
x_true = randn(n,1);
rhs = matvec(x_true);

%% 1. Direct solve: approximate at a tight tolerance, factorize, solve
tol = 1e-6;                                   % relative tolerance
b   = 16;                                     % block size
[H,info] = adaptive_peeling(matvec,tol,n,b);
X  = randn(n,20);                             % new random vectors, 20 more matvecs
Hr = recompress_peeling(H,X,matvec(X),tol);
F  = factorize_peeling_approximation(Hr);     % uses the stored factors only
x  = solve_peeling_approximation(F,rhs);      % solves Hr*x = rhs
direct_residual = norm(matvec(x)-rhs)/norm(rhs);   % residual with the matrix A
direct_error    = norm(x-x_true)/norm(x_true);

%% 2. Preconditioner: approximate at a loose tolerance, then iterate with A
tol_loose = 1e-2;
[H_loose,info_loose] = adaptive_peeling(matvec,tol_loose,n,b);
X  = randn(n,20);
Hr_loose = recompress_peeling(H_loose,X,matvec(X),tol_loose);
F_loose  = factorize_peeling_approximation(Hr_loose);
cg_tol = 1e-12;
[x_pcg,flag_pcg,~,iterations_pcg] = pcg(matvec,rhs,cg_tol,200, ...
    @(r) solve_peeling_approximation(F_loose,r));
[x_cg,flag_cg,~,iterations_cg] = pcg(matvec,rhs,cg_tol,200);   % no preconditioner
pcg_residual = norm(matvec(x_pcg)-rhs)/norm(rhs);

fprintf('Matrix size %d, block size %d\n',n,b);
fprintf('Direct solve, tolerance %.0e\n',tol);
fprintf('  ranks after recompression %s\n',mat2str([Hr.levels.rank]));
fprintf('  matvecs                   %d for the construction, 20 for the recompression\n', ...
    info.matvecs.total);
fprintf('  relative residual         %.2e\n',direct_residual);
fprintf('  relative solution error   %.2e\n',direct_error);
fprintf('  factorization storage     %.2f MB\n',F.storage.megabytes);
fprintf('Preconditioner, tolerance %.0e\n',tol_loose);
fprintf('  ranks after recompression %s\n',mat2str([Hr_loose.levels.rank]));
fprintf('  matvecs                   %d for the construction, 20 for the recompression\n', ...
    info_loose.matvecs.total);
fprintf('  conjugate gradient iterations to residual %.0e: %d with the preconditioner, %d without\n', ...
    cg_tol,iterations_pcg,iterations_cg);
fprintf('  relative residual         %.2e\n',pcg_residual);
