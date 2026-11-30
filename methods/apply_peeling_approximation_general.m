function Y = apply_peeling_approximation_general(H, X, mode)
%APPLY_PEELING_APPROXIMATION_GENERAL Apply a general peeling approximation.
%   Y = APPLY_PEELING_APPROXIMATION_GENERAL(H, X) returns H*X for the
%   approximation H returned by ADAPTIVE_PEELING_GENERAL or
%   RECOMPRESS_PEELING_GENERAL.
%   Y = APPLY_PEELING_APPROXIMATION_GENERAL(H, X, 'transpose') returns H'*X.
    if nargin < 3, mode = 'normal'; end
    if ~isstruct(H) || ~isfield(H,'format') || ~strcmp(H.format,'peeling_hodlr_general')
        error('apply_peeling_approximation_general:representation', ...
            'Expected the structure returned by adaptive_peeling_general.');
    end
    if size(X,1) ~= H.N
        error('apply_peeling_approximation_general:dimension', ...
            'Input vectors must have %d rows.',H.N);
    end
    transpose_mode = strncmpi(mode,'t',1);
    Y = full(zeros(H.N,size(X,2),'like',X));
    for ell = 1:numel(H.levels)
        Y = Y + apply_peeling_level_general(H.levels(ell), X, mode);
    end
    s = H.leaf_size;
    for block = 1:numel(H.diagonal_blocks)
        rows = (block-1)*s+(1:s);
        D = H.diagonal_blocks{block};
        if transpose_mode, D = D'; end
        Y(rows,:) = Y(rows,:) + D*X(rows,:);
    end
end
