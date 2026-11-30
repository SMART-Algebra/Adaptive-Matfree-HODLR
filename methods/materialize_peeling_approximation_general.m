function A = materialize_peeling_approximation_general(H, max_size)
%MATERIALIZE_PEELING_APPROXIMATION_GENERAL Dense matrix of a general peeling
% approximation, for checks on small problems. It refuses N > 4096 unless a
% larger limit max_size is given as the second argument.
    if nargin < 2, max_size = 4096; end
    if H.N > max_size
        error('materialize_peeling_approximation_general:size', ...
            'N=%d exceeds diagnostic limit %d.', H.N, max_size);
    end
    A = apply_peeling_approximation_general(H, eye(H.N));
end
