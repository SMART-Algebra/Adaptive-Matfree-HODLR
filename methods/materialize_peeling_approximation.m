function A = materialize_peeling_approximation(H, max_size)
%MATERIALIZE_PEELING_APPROXIMATION Dense matrix of a symmetric peeling
% approximation, for checks on small problems.
%   A = MATERIALIZE_PEELING_APPROXIMATION(H) returns the N-by-N matrix that
%   APPLY_PEELING_APPROXIMATION(H, .) applies. It refuses N > 1024 unless a
%   larger limit max_size is given as the second argument.
    if nargin < 2, max_size = 1024; end
    if H.N > max_size
        error('materialize_peeling_approximation:sizeLimit', ...
            'N=%d exceeds diagnostic limit %d. Apply the factors instead.',H.N,max_size);
    end
    A = zeros(H.N);
    for first = 1:32:H.N
        columns = first:min(first+31,H.N);
        E = sparse(columns,1:numel(columns),ones(1,numel(columns)),H.N,numel(columns));
        A(:,columns) = apply_peeling_approximation(H,E);
    end
end
