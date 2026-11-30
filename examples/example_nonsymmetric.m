%EXAMPLE_NONSYMMETRIC HODLR approximation of a nonsymmetric matrix from
% products with the matrix and with its transpose.
%
% The matrix is A = E'*inv(T)*E as in EXAMPLE_SYMMETRIC, but T is a sparse
% convection-diffusion matrix, so A is not symmetric. The general routine
% needs two function handles: X -> A*X and X -> A'*X.
%
% Run this script from any folder. It takes a few seconds.

run(fullfile(fileparts(mfilename('fullpath')),'..','setup_hodlr.m'));

%% The matrix and its transpose, as function handles
n  = 2048;
nx = 31;
T1 = @(m) spdiags(ones(m,1)*[-1 2 -1],-1:1,m,m);        % diffusion
D1 = @(m) spdiags(ones(m,1)*[-1 0 1]/2,-1:1,m,m);       % centered first difference
T  = kron(T1(nx),speye(n)) + kron(speye(nx),T1(n)) ...
   + 0.5*(kron(D1(nx),speye(n)) + kron(speye(nx),D1(n)));
on_line = (nx-1)/2*n + (1:n);                           % unknowns of the middle grid line
E = sparse(on_line,1:n,1,nx*n,n);                       % extends a vector on the line by zero
factors = decomposition(T,'lu');                        % computed once
matvec   = @(X) E'*(factors \(E*X));                    % A*X
matvec_t = @(X) E'*(factors'\(E*X));                    % A'*X

%% Construction
tol = 1e-6;
b   = 16;
rng(1);
[H,info] = adaptive_peeling_general(matvec,matvec_t,tol,n,b);

%% Recompression
X = randn(n,20);
[Hr,rec] = recompress_peeling_general(H,X,matvec(X),tol);

%% Apply the approximation and its transpose
x  = randn(n,1);
y  = apply_peeling_approximation_general(Hr,x);               % approximately A*x
yt = apply_peeling_approximation_general(Hr,x,'transpose');   % approximately A'*x

%% Audit with new random vectors, for A and for A'
Xa = randn(n,20);
AXa  = matvec(Xa);
ATXa = matvec_t(Xa);
audit_error   = norm(AXa -apply_peeling_approximation_general(Hr,Xa),'fro')/norm(AXa,'fro');
audit_error_t = norm(ATXa-apply_peeling_approximation_general(Hr,Xa,'transpose'),'fro')/norm(ATXa,'fro');

%% Storage: both orientations of every block and full leaves
storage = peeling_storage(Hr);

fprintf('Matrix size %d, tolerance %.0e, block size %d\n',n,tol,b);
fprintf('  accepted levels           %d (leaves of size %d)\n',H.L_used,H.leaf_size);
fprintf('  ranks per level           %s\n',mat2str([H.levels.rank]));
fprintf('  ranks after recompression %s\n',mat2str([Hr.levels.rank]));
fprintf('  matvecs                   %d with A and %d with A'' for the construction\n', ...
    info.matvecs.forward,info.matvecs.transpose);
fprintf('  error estimate before recompression %.2e\n',rec.e0);
fprintf('  audit error after recompression     %.2e (A), %.2e (A'')\n',audit_error,audit_error_t);
fprintf('  storage                   %.2f MB, %.1f%% of the dense matrix\n', ...
    storage.megabytes,storage.percent);
