function Y = apply_peeling_approximation(H, X)
%APPLY_PEELING_APPROXIMATION Apply a symmetric peeling approximation to vectors.
%   Y = APPLY_PEELING_APPROXIMATION(H, X) returns H*X for the approximation
%   H returned by ADAPTIVE_PEELING, FIXED_RANK_PEELING, or
%   RECOMPRESS_PEELING, and an N-by-k block X. The low-rank factors of the
%   levels and the dense leaves are applied directly; no dense N-by-N
%   matrix is formed, and the original operator is not needed.
    if ~isstruct(H) || ~isfield(H,'format') || ~strcmp(H.format,'peeling_hodlr')
        error('apply_peeling_approximation:representation', ...
            'Expected the structure returned by adaptive_peeling.');
    end
    if size(X,1) ~= H.N
        error('apply_peeling_approximation:dimension', ...
            'Input vectors must have %d rows.',H.N);
    end
    Y = full(zeros(H.N,size(X,2),'like',X));
    for ell = 1:numel(H.levels)
        Y = Y+apply_peeling_level(H.levels(ell),X);
    end
    s = H.leaf_size;
    for block = 1:numel(H.diagonal_blocks)
        rows = (block-1)*s+(1:s);
        Y(rows,:) = Y(rows,:)+H.diagonal_blocks{block}*X(rows,:);
    end
end
