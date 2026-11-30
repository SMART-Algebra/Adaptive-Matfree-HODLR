function matvec_S = schur_complement_operator(A, I1, I2, I3, solver)
%SCHUR_COMPLEMENT_OPERATOR
% Construct the matrix-free Schur complement operator associated with the
% partition [I1, I2, I3]. The Schur complement matrix is not formed.
%
% Input:
%   A          : sparse Poisson matrix of the whole grid
%   I1, I2     : subdomain index sets
%   I3         : separator index set
%   solver     : optional; 'cholesky' (default) factorizes A11 and A22 once
%                with pivoted sparse Cholesky; a struct with fields nx, ny,
%                nz selects the fast sine-transform solver of
%                poisson_box_dst_solver for subdomain boxes of that size
%                (both subdomains must have the same size)
%
% Output:
%   matvec_S   : function handle for applying
%                S = A33 - A31*A11^{-1}*A13 - A32*A22^{-1}*A23

    % Extract the corresponding blocks from A.
    A11 = A(I1, I1);
    A13 = A(I1, I3);
    A31 = A(I3, I1);
    A33 = A(I3, I3);

    A22 = A(I2, I2);
    A23 = A(I2, I3);
    A32 = A(I3, I2);

    if nargin < 5 || isempty(solver), solver = 'cholesky'; end
    if isstruct(solver)
        if numel(I1) ~= solver.nx*solver.ny*solver.nz || numel(I2) ~= numel(I1)
            error('schur_complement_operator:box','Subdomain sizes do not match the box.');
        end
        fast = poisson_box_dst_solver(solver.nx, solver.ny, solver.nz);
        solve1 = fast; solve2 = fast;
    else
        % Pivoted Cholesky factorizations are reused for all operator applies.
        [L1, ~, p1] = chol(A11, 'lower', 'vector');
        [L2, ~, p2] = chol(A22, 'lower', 'vector');
        solve1 = @(B) solve_cholesky(L1, p1, B);
        solve2 = @(B) solve_cholesky(L2, p2, B);
    end

    matvec_S = @apply_S;

    function Y = apply_S(X)
        % Apply the Schur complement to one or more vectors X.
        %   S * X = A33*X
        %         - A31*[ A11^{-1} * (A13*X) ]
        %         - A32*[ A22^{-1} * (A23*X) ].
        
        Y = A33 * X;

        T1 = A13 * X;
        Z1 = solve1(T1);
        Y = Y - A31 * Z1;

        T2 = A23 * X;
        Z2 = solve2(T2);
        Y = Y - A32 * Z2;
    end
end

function X = solve_cholesky(L, p, B)
%SOLVE_CHOLESKY
% Solve A*X = B using a pivoted Cholesky factorization A(p,p) = L*L'.

    Bp = B(p, :);
    Xp = L' \ (L \ Bp);

    X = zeros(size(B));
    X(p, :) = Xp;
end
