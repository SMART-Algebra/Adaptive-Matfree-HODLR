function [ATQ, Q, cost_randqb] = adaptive_randqb(matvec_A, matvec_AT, n, tol, max_rank, block_size)
%ADAPTIVE_RANDQB Adaptive randomized QB approximation of a whole matrix.
%   [ATQ, Q] = ADAPTIVE_RANDQB(matvec_A, matvec_AT, n, tol, max_rank, block_size)
%   builds a low-rank approximation A ~ Q*ATQ' of an m-by-n matrix from
%   products with A and A'. Q has orthonormal columns and ATQ = A'*Q.
%
%   The basis grows by block_size columns at a time (block Householder QR).
%   After each enlargement, block_size new Gaussian vectors Omega give the
%   error estimate ||A*Omega - Q*(ATQ'*Omega)||_F / ||A*Omega||_F, and the
%   method stops when the estimate is below tol. Adaptive peeling applies
%   the same enlargement and test to the sibling blocks of one level; the
%   paper compares the two methods on a whole matrix.
%
%   Input:
%     matvec_A    : function handle, matvec_A(X) returns A*X
%     matvec_AT   : function handle, matvec_AT(X) returns A'*X
%     n           : number of columns of A
%     tol         : relative tolerance of the test
%     max_rank    : largest rank allowed; if it is reached, the tolerance
%                   need not be met
%     block_size  : columns added per enlargement, and width of every test
%
%   Output:
%     ATQ         : n-by-r matrix A'*Q
%     Q           : m-by-r orthonormal basis
%     cost_randqb : 2*r, the matvecs spent on the basis and on ATQ (the
%                   tests are not included)
%
%   Random numbers are drawn from the global stream.

    validateattributes(block_size, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(max_rank, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    initial_width = min([block_size, max_rank, n]);
    Omega = randn(n, initial_width);
    A_omega = matvec_A(Omega);
    m = size(A_omega, 1);
    rank_cap = min([max_rank, m, n]);
    block_width = min(initial_width, rank_cap);
    A_omega = A_omega(:, 1:block_width);

    if block_width == 0
        Q = zeros(m, 0);
        ATQ = zeros(n, 0);
        cost_randqb = 0;
        return;
    end

    [V, ~] = qr_householder(A_omega);

    Y = cell2mat(V(1));
    W = 2*cell2mat(V(1));
    for j = 2:block_width
        v_vector = [zeros(j-1,1); cell2mat(V(j))];
        z = 2*v_vector - 2*W*(Y'*v_vector);
        W = [W z];
        Y = [Y v_vector];
    end

    Q = eye(m, block_width) - W*(Y'*eye(m, block_width));

    fullW = W;
    fullY = Y;

    ATQ = matvec_AT(Q);

    while true
        % Test before extending, including when the current basis is full.
        % The test sketch keeps its nominal width even for a clipped step.
        Omega_i = randn(n, block_size);
        R_i = matvec_A(Omega_i);
        A_approx_omega_i = Q*(ATQ'*Omega_i);
        sample_norm = norm(R_i, 'fro');
        if sample_norm == 0
            err = 0; % The zero operator has zero residual as well.
        else
            err = norm(R_i - A_approx_omega_i, 'fro') / sample_norm;
        end
        r = size(Q, 2);
        if err < tol || r >= rank_cap
            break;
        end

        block_width_i = min(block_size, rank_cap-r);
        R_i = R_i(:, 1:block_width_i);

        R_ii = R_i - fullY*(fullW'*R_i);
        [V, ~] = qr_householder(R_ii(size(Q,2)+1:end,:));

        W_i = fullW;
        Y_i = fullY;
        for j = 1:block_width_i
            v_vector = [zeros(j-1+size(Q,2),1); cell2mat(V(j))];
            z = 2*(v_vector - W_i*(Y_i'*v_vector));
            W_i = [W_i z];
            Y_i = [Y_i v_vector];
        end

        Q_i = eye(m, size(Q,2)+block_width_i);
        Q_i = Q_i(:, size(Q,2)+1:end);
        Q_i = Q_i - W_i*(Y_i'*Q_i);

        ATQ_i = matvec_AT(Q_i);

        ATQ = [ATQ ATQ_i];
        Q = [Q Q_i];
        fullW = W_i;
        fullY = Y_i;
    end

    rank = size(Q, 2);
    cost_randqb = 2*rank;
end
