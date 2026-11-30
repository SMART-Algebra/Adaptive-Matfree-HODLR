function X = solve_HODLR(F, B)
%SOLVE_HODLR Solve a linear system with a factorized HODLR approximation.
%   X = SOLVE_HODLR(F, B) returns the solution of H*X = B, where
%   F = FACTORIZE_HODLR(H) and B is an N-by-k block of right-hand sides.
%   The solve uses the factorization only: neither H nor the original
%   operator is needed.
%
%   X solves the system with the approximation H, not with the original
%   matrix A. For A*X = B, check the residual B - A*X with your matvec. If
%   it is not small enough, use the solve as a preconditioner in an
%   iterative method, for example
%       x = pcg(matvec, b, 1e-12, 100, @(r) solve_HODLR(F, r));
%   for a symmetric positive definite matrix, or gmres in general.
%
%   See also FACTORIZE_HODLR.
    if ~isstruct(F) || ~isscalar(F) || ~isfield(F,'format') || ...
            ~strcmp(F.format,'peeling_hodlr_factorization')
        error('solve_HODLR:representation', ...
            'Expected the structure returned by factorize_HODLR.');
    end
    if size(B,1) ~= F.N
        error('solve_HODLR:dimension', ...
            'The right-hand sides must have %d rows.',F.N);
    end
    X = solve_hodlr_node(F.root,full(B));
end
