function storage = peeling_storage(H)
%PEELING_STORAGE Stored entries of a peeling approximation.
% storage = peeling_storage(H) counts the entries that determine the
% approximation H returned by ADAPTIVE_PEELING, FIXED_RANK_PEELING, a
% recompression routine, or ADAPTIVE_PEELING_GENERAL, and compares them with
% the dense matrix.
%
% Symmetric format ('peeling_hodlr'). A level of rank r holds N*r entries:
% each sibling pair stores its two factors once, and the transposed block is
% not stored. The leaves hold one triangle each, s*(s+1)/2 entries for leaf
% size s, when every leaf is exactly symmetric (the default of the symmetric
% routines), and s^2 entries otherwise. The reference is N^2/2, the storage
% of the dense symmetric matrix up to its diagonal.
%
% General format ('peeling_hodlr_general'). A level of rank r holds 2*N*r
% entries (both orientations), the leaves hold s^2 entries each, and the
% reference is N^2.
%
% Fields: factor_entries, leaf_entries, entries (their sum), dense_entries,
% percent = 100*entries/dense_entries, megabytes = 8*entries/1e6 (real
% doubles), per_row = entries/N, symmetric_leaves (logical).
    if ~isstruct(H) || ~isfield(H,'format')
        error('peeling_storage:representation','Expected a peeling approximation.');
    end
    N = H.N;
    ranks = arrayfun(@(level) level_rank(level), H.levels);
    s = H.leaf_size;
    num_leaves = numel(H.diagonal_blocks);
    switch H.format
        case 'peeling_hodlr'
            factor_entries = N*sum(ranks);
            symmetric_leaves = all(cellfun(@(D) isequal(D,D'), H.diagonal_blocks));
            if symmetric_leaves
                leaf_entries = num_leaves*s*(s+1)/2;
            else
                leaf_entries = num_leaves*s^2;
            end
            dense_entries = N^2/2;
        case 'peeling_hodlr_general'
            factor_entries = 2*N*sum(ranks);
            symmetric_leaves = false;
            leaf_entries = num_leaves*s^2;
            dense_entries = N^2;
        otherwise
            error('peeling_storage:representation','Unknown format %s.',H.format);
    end
    entries = factor_entries+leaf_entries;
    storage = struct('factor_entries',factor_entries,'leaf_entries',leaf_entries, ...
        'entries',entries,'dense_entries',dense_entries, ...
        'percent',100*entries/dense_entries,'megabytes',8*entries/1e6, ...
        'per_row',entries/N,'symmetric_leaves',symmetric_leaves);
end

function r = level_rank(level)
% Column count of the stored factors of one level.
    if isfield(level,'fullQ')
        r = size(level.fullQ,2);
    else
        r = size(level.fullQ_LR,2);
    end
end
