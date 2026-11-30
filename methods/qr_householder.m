function [V, R] = qr_householder(Y)
%QR_HOUSEHOLDER
% Compute Householder reflectors for the QR factorization of Y.
%
% Input:
%   Y : matrix to be factorized
%
% Output:
%   V : cell array containing the Householder reflector vectors
%   R : upper triangular factor after applying the reflectors

    [m, n] = size(Y);

    R = Y;
    V = cell(1, n);

    for k = 1:n
        x = R(k:m, k);
        alpha = norm(x, 2);

        if alpha == 0
            % No new reflector is needed for a zero active column.
            v = [1; zeros(m-k, 1)];
        else
            s = -sign(x(1));
            if s == 0
                s = -1;
            end

            v = x;
            v(1) = v(1) - s * alpha;
            v = v / norm(v, 2);
        end

        % Apply H_k = I - 2*v*v' to the active trailing block.
        R(k:m, k:n) = R(k:m, k:n) - 2 * v * (v' * R(k:m, k:n));
        V{k} = v;
    end

    % Remove tiny roundoff entries below the triangular part.
    for i = 2:m
        jmax = min(i-1, n);
        if jmax > 0
            R(i, 1:jmax) = 0;
        end
    end
end
