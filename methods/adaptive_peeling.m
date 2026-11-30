function [H, info] = adaptive_peeling(matvec, tol, N, blocksize, opts)
%ADAPTIVE_PEELING HODLR approximation of a symmetric matrix from matvecs.
%   H = ADAPTIVE_PEELING(matvec, tol, N, blocksize) builds an HODLR
%   approximation of a real symmetric N-by-N matrix A that is available only
%   through products with blocks of vectors, matvec(X) = A*X. The user gives
%   a relative tolerance instead of ranks.
%
%   The algorithm compresses the off-diagonal (sibling) blocks one level at a
%   time, from the two largest blocks to the smallest. At each level it
%   enlarges the bases of all sibling blocks by `blocksize` columns at a
%   time. After each enlargement it draws `blocksize` new Gaussian vectors
%   and computes the error estimate
%       || (R - Ht) Omega ||_F / || R Omega ||_F ,
%   where R is the matrix minus the levels accepted so far, Ht is the
%   current approximation of the sibling blocks of the level, Omega is
%   nonzero on the right sibling blocks, and the products are restricted to
%   the left sibling blocks. The level is accepted when the estimate is at
%   most tol.
%   The accepted level is subtracted, and the next level is compressed from
%   products with the remaining matrix. At the end the dense diagonal blocks
%   (leaves) are recovered with Rademacher probes.
%
%   Partition. Level l splits the index range 1:N into 2^l contiguous blocks
%   of equal size N/2^l, so the matrix must already be in an ordering in
%   which the off-diagonal blocks have low numerical rank. A depth L needs
%   2^L to divide N.
%
%   Termination. A level whose rank reaches half the sibling-block size (the
%   rank cutoff) is the last level: one more test accepts or discards it.
%   With the default options the levels are attempted while the sibling
%   blocks have at least `blocksize` rows. If the construction stops early,
%   the leaves are larger. If no level is accepted, the result is one dense
%   N-by-N leaf, and a warning is issued.
%
%   Input:
%     matvec    : function handle, matvec(X) returns A*X for an N-by-k block
%                 X with k <= blocksize. X is a full matrix during the
%                 construction and a sparse matrix during the recovery of
%                 the diagonal blocks; use full(X) in the handle if needed.
%     tol       : relative tolerance of every test, 0 < tol < 1
%     N         : matrix size
%     blocksize : columns added per enlargement, and width of every test
%     opts      : optional struct with fields
%       max_levels        (Inf)   intended depth: no level beyond it is tried
%       rank_cutoff       (true)  false lifts the rank cutoff: a basis grows
%                                 for as long as another increment fits in
%                                 the sibling block, and a level is discarded
%                                 only if its test still fails then
%       max_leaf_size     (1024)  error if the dense leaves would be larger;
%                                 raise it to allow larger leaves (the leaves
%                                 hold N*leaf_size entries in total)
%       symmetrize_leaves (true)  replace each recovered leaf D by (D+D')/2
%       construction_stream ([])  RandStream for the Gaussian samples
%       recovery_stream     ([])  RandStream for the Rademacher probes;
%                                 an empty stream means the global stream
%       level_observer      ([])  diagnostic hook, called once per attempted
%                                 level as observation = f(factors, record)
%                                 with the factors under the last test of the
%                                 level (fields size, nb, fullQ, fullHQ) and
%                                 the record described below; it must not
%                                 draw random numbers from the streams above
%
%   Output:
%     H    : struct with fields
%       format          'peeling_hodlr'
%       N               matrix size
%       levels          struct array, one entry per accepted level, coarsest
%                       first. For the sibling pair with index sets I (left)
%                       and J (right), the approximation of A(I,J) is
%                       fullQ(I,:)*fullHQ(J,:)', and that of A(J,I) is its
%                       transpose. fullQ(I,:) has orthonormal columns.
%                       levels(l).rank is the number of columns.
%       diagonal_blocks cell array of the dense leaves
%       leaf_size       size of the leaves, N/2^L_used
%       L_used          number of accepted levels
%     info : struct with fields
%       levels          one record per attempted level: level, rank, the
%                       last error_estimate, accepted, stop_reason, and
%                       observation (output of opts.level_observer)
%       matvecs         columns passed to matvec: construction, recovery, total
%       accepted_depth  number of accepted levels (H.L_used)
%       intended_depth  number of levels that the options allow
%
%   Apply H with APPLY_PEELING_APPROXIMATION(H, X). Reduce the ranks with
%   RECOMPRESS_PEELING. Count the stored entries with PEELING_STORAGE.
%   For a nonsymmetric matrix use ADAPTIVE_PEELING_GENERAL.
%
%   Random numbers. Without streams the routine draws from the global
%   stream, first the Gaussian samples of all levels, then the Rademacher
%   signs of the leaves. Call rng(seed) before the routine to repeat a run.

if nargin < 5, opts = struct(); end
validateattributes(N, {'numeric'}, {'scalar','real','finite','integer','positive'});
validateattributes(blocksize, {'numeric'}, {'scalar','real','finite','integer','positive'});
validateattributes(tol, {'numeric'}, {'scalar','real','finite','nonnegative'});
validateattributes(opts, {'struct'}, {'scalar'});
opts = set_default_options(opts);
N = double(N);
blocksize = double(blocksize);

intended_depth = 0;
while intended_depth < opts.max_levels && mod(N,2^(intended_depth+1)) == 0 ...
        && N/2^(intended_depth+1) >= blocksize
    intended_depth = intended_depth+1;
end
matvec_count = struct('construction',0,'recovery',0);
stage = 'construction';
info = struct('levels',[],'matvecs',[],'accepted_depth',0,'intended_depth',intended_depth);

% Detect a forced dense leaf before applying the operator or drawing
% random vectors. A stop at a rank cutoff is checked again before recovery.
if intended_depth == 0
    check_leaf_size(N,N,opts.max_leaf_size);
end

% Accepted levels, coarsest first. The residual after level k is the
% operator minus the stored levels 1..k, subtracted in that order.
levels = struct('size',{},'nb',{},'fullQ',{},'fullHQ',{}, ...
    'rank',{},'err',{},'level',{},'accepted',{},'L_used',{});

L_used = 0;
for level = 1:intended_depth
    num_blocks = 2^level;
    s = N/num_blocks;                         % sibling-block size

    % Initial sample on the right (even) sibling blocks, bases of the left
    % (odd) row blocks, and coefficients through one more block product.
    X0 = structured_draw(num_blocks,s);
    HX0 = residual_apply(level-1,X0);
    [Q_total,W_total,Y_total] = initial_basis(HX0,num_blocks,s);
    HQ_total = residual_apply(level-1,Q_total);

    % Enlarge the bases until the test passes or the rank limit is reached.
    while true
        candidate = struct('size',[s,s],'nb',num_blocks,'fullQ',Q_total,'fullHQ',HQ_total);
        current_rank = size(Q_total,2);
        [HXtest,rel_error] = run_test(level,candidate,num_blocks,s);
        if opts.rank_cutoff
            reached_limit = current_rank >= s/2;
        else                                  % cutoff lifted: no further increment fits
            reached_limit = current_rank + blocksize > s;
        end
        if rel_error <= tol
            accepted = true; reason = 'tolerance_met';
            break;
        elseif reached_limit
            accepted = false;
            if opts.rank_cutoff
                reason = 'rank_half_reached_but_tolerance_not_met';
            else
                reason = 'next_increment_exceeds_block_size';
            end
            break;
        end
        % The test sample becomes the next increment of the bases.
        [Q_new,W_total,Y_total] = extend_basis(HXtest,Q_total,W_total,Y_total,num_blocks,s);
        HQ_new = residual_apply(level-1,Q_new);
        HQ_total = [HQ_total HQ_new]; %#ok<AGROW>
        Q_total  = [Q_total  Q_new];  %#ok<AGROW>
    end

    record = struct('level',level,'rank',current_rank,'error_estimate',rel_error, ...
        'accepted',accepted,'stop_reason',reason,'observation',[]);
    if ~isempty(opts.level_observer)
        record.observation = opts.level_observer(candidate,record);
    end
    info.levels = [info.levels,record];

    if ~accepted
        break;                                % the level is discarded
    end
    levels(level) = struct('size',[s,s],'nb',num_blocks,'fullQ',Q_total,'fullHQ',HQ_total, ...
        'rank',current_rank,'err',rel_error,'level',level,'accepted',true,'L_used',[]);
    L_used = level;
    if opts.rank_cutoff && current_rank >= s/2
        break;                                % accepted at the rank cutoff: last level
    end
end
for j = 1:L_used
    levels(j).L_used = L_used;
end

%% Recover the dense diagonal blocks with Rademacher probes
leaf_size  = N/2^L_used;
num_blocks = 2^L_used;
check_leaf_size(N,leaf_size,opts.max_leaf_size);
if L_used == 0
    warning('adaptive_peeling:uncompressedLeaf', ...
        ['No HODLR level was accepted for N=%d (equal splits require ', ...
         'integer sibling sizes at least blocksize=%d). Returning one ', ...
         'dense N-by-N leaf, approximately %.3g MiB for real doubles.'], ...
        N,blocksize,8*N*N/1024^2);
end

% One vector of independent signs per leaf. All signs are drawn first.
stage = 'recovery';
if isempty(opts.recovery_stream)
    sign_vectors = 2*(rand(leaf_size,num_blocks) > 0.5) - 1;
else
    sign_vectors = 2*(rand(opts.recovery_stream,leaf_size,num_blocks) > 0.5) - 1;
end
diagonal_blocks = cell(num_blocks,1);
for b = 1:num_blocks
    diagonal_blocks{b} = zeros(leaf_size);
end

% Probe in batches of at most blocksize columns, so that no dense
% N-by-leaf_size sample is formed.
for first = 1:blocksize:leaf_size
    columns = first:min(first+blocksize-1,leaf_size);
    width = numel(columns);
    P = spalloc(N,width,num_blocks*width);
    for b = 1:num_blocks
        rows = (b-1)*leaf_size+columns;
        P(rows,:) = spdiags(sign_vectors(columns,b),0,width,width);
    end
    S = residual_apply(L_used,P);
    for b = 1:num_blocks
        rows = block_indices(b,leaf_size);
        diagonal_blocks{b}(:,columns) = S(rows,:).*sign_vectors(columns,b)';
    end
end

% Symmetric part of every recovered leaf (the matrix is symmetric).
if opts.symmetrize_leaves
    for b = 1:num_blocks
        diagonal_blocks{b} = (diagonal_blocks{b}+diagonal_blocks{b}')/2;
    end
end

H = struct('format','peeling_hodlr','N',N,'levels',levels, ...
    'diagonal_blocks',{diagonal_blocks},'leaf_size',leaf_size,'L_used',L_used);
matvec_count.total = matvec_count.construction+matvec_count.recovery;
info.matvecs = matvec_count;
info.accepted_depth = L_used;

% ---------------------------------------------------------------- nested
    function Y = residual_apply(k,X)
    % (A - accepted levels 1..k) * X, with the columns of X counted.
        matvec_count.(stage) = matvec_count.(stage)+size(X,2);
        Y = matvec(X);
        for m = 1:k
            Y = Y - apply_peeling_level(levels(m),X);
        end
    end

    function [HXtest,rel_error] = run_test(ell,candidate,nb,s)
    % Error estimate of the candidate on a new structured Gaussian sample.
        Xtest = structured_draw(nb,s);
        HXtest = residual_apply(ell-1,Xtest);
        H_offdiag_test = zeros(N, blocksize);
        for b = 1:2:nb
            rows = block_indices(b, s);
            H_offdiag_test(rows,:) = HXtest(rows,:);
        end
        sample_norm = norm(H_offdiag_test,'fro');
        residual_norm = norm(H_offdiag_test-apply_peeling_level(candidate,Xtest),'fro');
        if sample_norm == 0 && residual_norm == 0
            rel_error = 0;
        else
            rel_error = residual_norm/sample_norm;
        end
    end

    function X = structured_draw(nb,s)
    % Gaussian entries on the right (even) sibling blocks, zero elsewhere.
        X = zeros(N, blocksize);
        for b = 1:nb
            if mod(b,2) == 0
                idx = block_indices(b, s);
                if isempty(opts.construction_stream)
                    X(idx,:) = randn(s,blocksize);
                else
                    X(idx,:) = randn(opts.construction_stream,s,blocksize);
                end
            end
        end
    end

end


% -------------------------------------------------------------------------
function idx = block_indices(block_id, block_size)
% Contiguous indices of one block of the current level.
    idx = (block_id-1)*block_size + 1 : block_id*block_size;
end

function [Q_total,W_total,Y_total] = initial_basis(HX0,nb,s)
% Householder QR of the sample in every left (odd) row block. Returns the
% stacked orthonormal bases Q = I - W*Y' (first columns) and the factors W
% and Y, which EXTEND_BASIS reuses.
    N = size(HX0,1); blocksize = size(HX0,2);
    Q_total = zeros(N, blocksize);
    W_total = zeros(N, blocksize);
    Y_total = zeros(N, blocksize);
    for b = 1:2:nb
        rows = block_indices(b, s);
        sample_block = HX0(rows,:);

        [m,n] = size(sample_block);
        [V,~] = qr_householder(sample_block);

        Y = cell2mat(V(1));
        W = 2*cell2mat(V(1));

        for j = 2:blocksize
            v = [zeros(j-1,1); cell2mat(V(j))];
            z = 2*v - 2*W*(Y'*v);
            W = [W z]; %#ok<AGROW>
            Y = [Y v]; %#ok<AGROW>
        end

        Q = eye(m,n) - W*(Y'*eye(m,n));

        Q_total(rows,:) = Q;
        W_total(rows,:) = W;
        Y_total(rows,:) = Y;
    end
end

function [Q_new,W_new,Y_new] = extend_basis(HXtest,Q_total,W_total,Y_total,nb,s)
% Append blocksize orthonormal columns per left row block from a new
% sample, without refactorizing the earlier samples. Returns only the new
% columns Q_new and the extended factors W and Y.
    N = size(HXtest,1); blocksize = size(HXtest,2);
    Q_new = zeros(N, blocksize);
    W_new = zeros(N, size(Q_total,2) + blocksize);
    Y_new = zeros(N, size(Q_total,2) + blocksize);

    for b = 1:2:nb
        rows = block_indices(b, s);
        sample_block = HXtest(rows,:);

        [m,ni] = size(sample_block);

        residual_block = sample_block ...
            - Y_total(rows,:) * (W_total(rows,:)' * sample_block);

        [V,~] = qr_householder(residual_block(size(Q_total,2)+1:end,:));

        Wi = W_total(rows,:);
        Yi = Y_total(rows,:);

        for j = 1:blocksize
            v = [zeros(j-1+size(Q_total,2),1); cell2mat(V(j))];
            z = 2*(v - Wi*(Yi'*v));
            Wi = [Wi z]; %#ok<AGROW>
            Yi = [Yi v]; %#ok<AGROW>
        end

        Qi = eye(m, size(Q_total,2) + ni);
        Qi = Qi(:, size(Q_total,2)+1:end);
        Qi = Qi - Wi*(Yi'*Qi);

        Q_new(rows,:) = Qi;
        W_new(rows,:) = Wi;
        Y_new(rows,:) = Yi;
    end
end

function check_leaf_size(N,leaf_size,max_leaf_size)
% Guard the dense leaves, including the fallback of one N-by-N leaf.
    if leaf_size > max_leaf_size
        error('adaptive_peeling:leafSizeLimit', ...
            ['Dense leaf size %d exceeds opts.max_leaf_size=%d. Recovery ', ...
             'would retain approximately %.3g MiB of real-double leaf ', ...
             'data. Use a dimension admitting more equal splits, a smaller ', ...
             'blocksize where appropriate, or explicitly raise ', ...
             'max_leaf_size in the fifth input argument.'], ...
            leaf_size,max_leaf_size,8*N*leaf_size/1024^2);
    end
end

function opts = set_default_options(opts)
    defaults = struct('max_levels',Inf,'rank_cutoff',true,'max_leaf_size',1024, ...
        'symmetrize_leaves',true,'construction_stream',[],'recovery_stream',[], ...
        'level_observer',[]);
    names = fieldnames(opts);
    unknown = setdiff(names,fieldnames(defaults));
    if ~isempty(unknown)
        error('adaptive_peeling:unknownOption','Unknown option "%s".',unknown{1});
    end
    names = fieldnames(defaults);
    for k = 1:numel(names)
        if ~isfield(opts,names{k}), opts.(names{k}) = defaults.(names{k}); end
    end
    validateattributes(opts.max_leaf_size,{'numeric'}, ...
        {'scalar','real','finite','integer','positive'});
    validateattributes(opts.max_levels,{'numeric'},{'scalar','real','positive'});
    if isfinite(opts.max_levels)
        validateattributes(opts.max_levels,{'numeric'},{'integer'});
    end
    validateattributes(opts.rank_cutoff,{'logical'},{'scalar'});
    validateattributes(opts.symmetrize_leaves,{'logical'},{'scalar'});
    for name = {'construction_stream','recovery_stream'}
        value = opts.(name{1});
        if ~isempty(value) && ~isa(value,'RandStream')
            error('adaptive_peeling:stream','Streams must be empty or RandStream objects.');
        end
    end
    if ~isempty(opts.level_observer) && ~isa(opts.level_observer,'function_handle')
        error('adaptive_peeling:observer','level_observer must be a function handle.');
    end
end
