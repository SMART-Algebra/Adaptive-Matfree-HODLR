function Y = apply_permuted_operator(matvec_S, X, perm)
%APPLY_PERMUTED_OPERATOR
% Apply the reordered operator S_perm = S(perm,perm) without forming S.
%
% Input:
%   matvec_S : handle for the natural-order Schur complement
%   X        : vectors in permuted coordinates
%   perm     : permutation vector
%
% Output:
%   Y        : product S_perm * X in permuted coordinates

    N = numel(perm);

    % Move X from permuted coordinates to natural coordinates.
    X_natural = zeros(N, size(X, 2));
    X_natural(perm, :) = X;

    % Apply the natural-order operator.
    Y_natural = matvec_S(X_natural);

    % Return the result in permuted coordinates.
    Y = Y_natural(perm, :);
end
