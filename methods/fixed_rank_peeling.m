function H = fixed_rank_peeling(matvec, ranks, N, opts)
%FIXED_RANK_PEELING HODLR approximation from matvecs with prescribed ranks.
%   H = FIXED_RANK_PEELING(matvec, ranks, N) runs peeling for a real
%   symmetric N-by-N matrix with a given rank for every level and without
%   tests. It is the baseline that the paper compares with ADAPTIVE_PEELING.
%
%   Level l draws exactly ranks(l) Gaussian columns on the right sibling
%   blocks, forms orthonormal bases of the sampled ranges, computes the
%   coefficients with one more block product, and subtracts the level. The
%   diagonal blocks are recovered with the Rademacher probes of
%   ADAPTIVE_PEELING and replaced by their symmetric parts. The construction
%   uses exactly 2*sum(ranks) + N/2^L matvecs for L = numel(ranks) levels.
%
%   Input:
%     matvec : function handle, matvec(X) returns A*X
%     ranks  : vector of ranks, coarsest level first
%     N      : matrix size; 2^numel(ranks) must divide N
%     opts   : optional struct with fields
%       max_leaf_size     (1024)  error if the dense leaves would be larger
%       probe_width       (32)    columns per block product in the recovery
%       symmetrize_leaves (true)  false returns the leaves as recovered
%
%   Output:
%     H : struct in the 'peeling_hodlr' format of ADAPTIVE_PEELING, so that
%         APPLY_PEELING_APPROXIMATION, RECOMPRESS_PEELING, and
%         PEELING_STORAGE apply.
%
%   Random numbers are drawn from the global stream.

if nargin < 4, opts = struct(); end
if ~isfield(opts,'max_leaf_size'), opts.max_leaf_size = 1024; end
if ~isfield(opts,'probe_width'), opts.probe_width = 32; end
if ~isfield(opts,'symmetrize_leaves'), opts.symmetrize_leaves = true; end
validateattributes(opts.symmetrize_leaves, {'logical'}, {'scalar'});
validateattributes(N, {'numeric'}, {'scalar','real','finite','integer','positive'});
validateattributes(ranks, {'numeric'}, {'vector','real','finite','integer','positive'});
validateattributes(opts.max_leaf_size, {'numeric'}, {'scalar','integer','positive'});
validateattributes(opts.probe_width, {'numeric'}, {'scalar','integer','positive'});
N = double(N); ranks = double(ranks(:).');
L = numel(ranks);
leaf_size = N / 2^L;
if leaf_size ~= floor(leaf_size) || leaf_size < 1
    error('fixed_rank_peeling:depth', ...
        'N=%d does not admit %d equal halvings.', N, L);
end
if leaf_size > opts.max_leaf_size
    error('fixed_rank_peeling:leafSizeLimit', ...
        'Dense leaf size %d exceeds opts.max_leaf_size=%d.', leaf_size, opts.max_leaf_size);
end

residual_apply = matvec;
levels = struct('size',{},'nb',{},'fullQ',{},'fullHQ',{}, ...
    'rank',{},'err',{},'level',{},'accepted',{},'L_used',{});

for level = 1:L
    r = ranks(level);
    num_blocks = 2^level;
    s = N / num_blocks;
    if r > s
        error('fixed_rank_peeling:rank', ...
            'Prescribed rank %d at level %d exceeds the sibling block size %d.', r, level, s);
    end

    % Gaussian samples on the right sibling blocks (even block indices).
    X0 = zeros(N, r);
    for b = 2:2:num_blocks
        idx = (b-1)*s + (1:s);
        X0(idx,:) = randn(s, r);
    end
    HX0 = residual_apply(X0);

    % Orthonormal bases of the sampled left-right ranges (odd block rows).
    Q_total = zeros(N, r);
    for b = 1:2:num_blocks
        rows = (b-1)*s + (1:s);
        [Q,~] = qr(HX0(rows,:), 0);
        Q_total(rows,:) = Q;
    end

    % Coefficients through one block product with the current residual.
    HQ_total = residual_apply(Q_total);

    this_level = struct('size',[s,s],'nb',num_blocks,'fullQ',Q_total,'fullHQ',HQ_total, ...
        'rank',r,'err',NaN,'level',level,'accepted',true,'L_used',L);
    levels(end+1) = this_level; %#ok<AGROW>

    previous_apply = residual_apply;
    residual_apply = @(X) previous_apply(X) - apply_peeling_level(this_level, X);
end

%% Extract the diagonal leaves using batched Rademacher probes.
num_blocks = 2^L;
sign_vectors = 2*(rand(leaf_size,num_blocks) > 0.5) - 1;
diagonal_blocks = cell(num_blocks,1);
for b = 1:num_blocks
    diagonal_blocks{b} = zeros(leaf_size);
end
for first = 1:opts.probe_width:leaf_size
    columns = first:min(first+opts.probe_width-1,leaf_size);
    width = numel(columns);
    P = spalloc(N,width,num_blocks*width);
    for b = 1:num_blocks
        rows = (b-1)*leaf_size+columns;
        P(rows,:) = spdiags(sign_vectors(columns,b),0,width,width);
    end
    S = residual_apply(P);
    for b = 1:num_blocks
        rows = (b-1)*leaf_size + (1:leaf_size);
        diagonal_blocks{b}(:,columns) = S(rows,:).*sign_vectors(columns,b)';
    end
end

% Symmetric part of every recovered leaf (the operator is symmetric).
if opts.symmetrize_leaves
    for b = 1:num_blocks
        diagonal_blocks{b} = (diagonal_blocks{b}+diagonal_blocks{b}')/2;
    end
end

H = struct('format','peeling_hodlr','N',N,'levels',levels, ...
    'diagonal_blocks',{diagonal_blocks},'leaf_size',leaf_size,'L_used',L);
end
