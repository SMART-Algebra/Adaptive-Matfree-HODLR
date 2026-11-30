function [H, info] = adaptive_peeling_general(matvec, matvec_t, tol, N, blocksize, opts)
%ADAPTIVE_PEELING_GENERAL HODLR approximation of a general matrix from matvecs.
%   H = ADAPTIVE_PEELING_GENERAL(matvec, matvec_t, tol, N, blocksize) builds
%   an HODLR approximation of a real N-by-N matrix A, not necessarily
%   symmetric, from products with A and with its transpose:
%   matvec(X) = A*X and matvec_t(X) = A'*X.
%
%   The method is that of ADAPTIVE_PEELING, with both directed sibling
%   blocks approximated at every level: for a sibling pair with index sets
%   I (left) and J (right), the blocks A(I,J) and A(J,I). Each orientation
%   has its own structured Gaussian sample and its own basis, and the
%   coefficients are computed with the transpose. One error estimate
%   combines both orientations (the square root of the sum of the squared
%   residual norms over the sum of the squared sample norms) and decides
%   whether the level is accepted. A failed test adds `blocksize` columns
%   to both orientations. The diagonal blocks are recovered with Rademacher
%   probes as in ADAPTIVE_PEELING and are not symmetrized.
%
%   Each increment costs four block products of width `blocksize` (one with
%   A and one with A' per orientation), where the symmetric routine needs
%   two. For a symmetric matrix, ADAPTIVE_PEELING is therefore cheaper.
%
%   Input:
%     matvec    : function handle, matvec(X) returns A*X for an N-by-k block
%                 X with k <= blocksize (X is sparse during the recovery of
%                 the diagonal blocks; use full(X) in the handle if needed)
%     matvec_t  : function handle, matvec_t(X) returns A'*X
%     tol       : relative tolerance of every test, 0 < tol < 1
%     N         : matrix size; a depth L needs 2^L to divide N
%     blocksize : columns added per orientation at each enlargement, and
%                 width of the two samples of every test
%     opts      : optional struct with fields
%       cutoff_fraction (1/4)   rank cutoff as a fraction of the
%                               sibling-block size: a level whose rank
%                               reaches it is the last level. The symmetric
%                               routine uses 1/2; the general routine spends
%                               twice the matvecs per column, which gives 1/4.
%       max_levels      (Inf)   intended depth: no level beyond it is tried
%       rank_cutoff     (true)  false lifts the rank cutoff as in
%                               ADAPTIVE_PEELING; not combined with
%                               cutoff_fraction
%       max_leaf_size   (1024)  error if the dense leaves would be larger
%
%   Output:
%     H    : struct with format 'peeling_hodlr_general' and fields N,
%            levels, diagonal_blocks, leaf_size, L_used. For a sibling pair
%            (I,J) of level l, the approximation of A(I,J) is
%            fullQ_LR(I,:)*fullHTQ_LR(J,:)' and that of A(J,I) is
%            fullQ_RL(J,:)*fullHTQ_RL(I,:)'. levels(l).rank is the number of
%            columns per orientation.
%     info : struct with fields
%       levels          one record per attempted level: level, rank, the
%                       last error_estimate, accepted, stop_reason
%       matvecs         columns passed to the handles: forward, transpose, total
%       accepted_depth  number of accepted levels (H.L_used)
%
%   Apply H with APPLY_PEELING_APPROXIMATION_GENERAL(H, X) or, for the
%   transpose, APPLY_PEELING_APPROXIMATION_GENERAL(H, X, 'transpose').
%   Reduce the ranks with RECOMPRESS_PEELING_GENERAL.
%
%   Random numbers are drawn from the global stream. Call rng(seed) before
%   the routine to repeat a run.

if nargin < 6, opts = struct(); end
validateattributes(N, {'numeric'}, {'scalar','real','finite','integer','positive'});
validateattributes(blocksize, {'numeric'}, {'scalar','real','finite','integer','positive'});
validateattributes(tol, {'numeric'}, {'scalar','real','finite','nonnegative'});
if ~isfield(opts,'max_leaf_size'), opts.max_leaf_size = 1024; end
if ~isfield(opts,'rank_cutoff'), opts.rank_cutoff = true; end
validateattributes(opts.rank_cutoff, {'logical'}, {'scalar'});
if ~opts.rank_cutoff && isfield(opts,'cutoff_fraction')
    error('adaptive_peeling_general:cutoffConflict', ...
        'opts.cutoff_fraction has no effect when opts.rank_cutoff is false.');
end
if ~isfield(opts,'cutoff_fraction'), opts.cutoff_fraction = 1/4; end
validateattributes(opts.cutoff_fraction, {'numeric'}, {'scalar','real','positive','<=',1});
if ~isfield(opts,'max_levels'), opts.max_levels = Inf; end
validateattributes(opts.max_levels, {'numeric'}, {'scalar','real','positive'});
if isfinite(opts.max_levels)
    validateattributes(opts.max_levels, {'numeric'}, {'integer'});
end
N = double(N); blocksize = double(blocksize);

info = struct('levels',[],'matvecs',[],'accepted_depth',0);
levels = struct('size',{},'nb',{},'fullQ_LR',{},'fullHTQ_LR',{}, ...
    'fullQ_RL',{},'fullHTQ_RL',{},'rank',{},'err',{},'level',{},'accepted',{},'L_used',{});
matvec_count = struct('forward',0,'transpose',0);

% The residual and its transpose: the operator minus the accepted levels.
residual_apply   = @counted_forward;
residual_apply_t = @counted_transpose;

level = 1; L_used = 0; stop_peeling = false;

while ~stop_peeling
    num_blocks = 2^level;
    s = N / num_blocks;
    if s ~= floor(s) || s < blocksize
        break;
    end
    odd_blocks  = 1:2:num_blocks;   % left children (rows of LR, cols of RL)
    even_blocks = 2:2:num_blocks;   % right children (cols of LR, rows of RL)

    % ---- initial samples, one per orientation -------------------------
    Om_R = structured_gaussian(N, s, even_blocks, blocksize);   % probes right children
    Om_L = structured_gaussian(N, s, odd_blocks,  blocksize);   % probes left children
    Y_LR = mask_rows(residual_apply(Om_R), s, odd_blocks);      % left rows  <- H(alpha,beta)
    Y_RL = mask_rows(residual_apply(Om_L), s, even_blocks);     % right rows <- H(beta,alpha)

    [Q_LR, W_LR, V_LR] = init_block_bases(Y_LR, s, odd_blocks,  blocksize, N);
    [Q_RL, W_RL, V_RL] = init_block_bases(Y_RL, s, even_blocks, blocksize, N);
    HTQ_LR = residual_apply_t(Q_LR);   % rows on even blocks: H(alpha,beta)'*Q_alpha
    HTQ_RL = residual_apply_t(Q_RL);   % rows on odd blocks:  H(beta,alpha)'*Q_beta

    done_level = false;
    while ~done_level
        candidate = struct('size',[s,s],'nb',num_blocks, ...
            'fullQ_LR',Q_LR,'fullHTQ_LR',HTQ_LR,'fullQ_RL',Q_RL,'fullHTQ_RL',HTQ_RL);
        current_rank = size(Q_LR,2);

        % ---- fresh test samples, one per orientation ------------------
        Om_R = structured_gaussian(N, s, even_blocks, blocksize);
        Om_L = structured_gaussian(N, s, odd_blocks,  blocksize);
        T_LR = mask_rows(residual_apply(Om_R), s, odd_blocks);
        T_RL = mask_rows(residual_apply(Om_L), s, even_blocks);
        A_LR = mask_rows(apply_peeling_level_general(candidate, Om_R), s, odd_blocks);
        A_RL = mask_rows(apply_peeling_level_general(candidate, Om_L), s, even_blocks);

        den2 = norm(T_LR,'fro')^2 + norm(T_RL,'fro')^2;
        num2 = norm(T_LR - A_LR,'fro')^2 + norm(T_RL - A_RL,'fro')^2;
        if den2 == 0 && num2 == 0
            rel_error = 0;
        elseif den2 == 0
            rel_error = Inf;
        else
            rel_error = sqrt(num2/den2);
        end
        if opts.rank_cutoff
            reached_limit = current_rank >= opts.cutoff_fraction * s;
            rejection = 'rank_cutoff_reached_but_tolerance_not_met';
        else                     % cutoff lifted: no further increment fits
            reached_limit = current_rank + blocksize > s;
            rejection = 'next_increment_exceeds_block_size';
        end

        if rel_error <= tol
            done_level = true;
            record_level(current_rank, rel_error, level, true, 'tolerance_met');
            levels(end+1).size = [s,s];
            levels(end).nb = num_blocks;
            levels(end).fullQ_LR = Q_LR;   levels(end).fullHTQ_LR = HTQ_LR;
            levels(end).fullQ_RL = Q_RL;   levels(end).fullHTQ_RL = HTQ_RL;
            levels(end).rank = current_rank;
            levels(end).err = rel_error;
            levels(end).level = level;
            levels(end).accepted = true;

            prev = residual_apply; prev_t = residual_apply_t; acc = candidate;
            residual_apply   = @(X) prev(X)   - apply_peeling_level_general(acc, X);
            residual_apply_t = @(X) prev_t(X) - apply_peeling_level_general(acc, X, 'transpose');
            L_used = level;
            if (opts.rank_cutoff && reached_limit) || level >= opts.max_levels
                stop_peeling = true;
            end

        elseif reached_limit
            done_level = true; stop_peeling = true;
            record_level(current_rank, rel_error, level, false, rejection);

        else
            % ---- extend both orientations by blocksize columns ---------
            r_old = current_rank;
            [Qn_LR, W_LR, V_LR] = extend_block_bases(W_LR, V_LR, T_LR, s, odd_blocks,  r_old, blocksize, N);
            [Qn_RL, W_RL, V_RL] = extend_block_bases(W_RL, V_RL, T_RL, s, even_blocks, r_old, blocksize, N);
            HTQ_LR = [HTQ_LR, residual_apply_t(Qn_LR)];
            HTQ_RL = [HTQ_RL, residual_apply_t(Qn_RL)];
            Q_LR = [Q_LR, Qn_LR];
            Q_RL = [Q_RL, Qn_RL];
        end
    end
    if ~stop_peeling, level = level + 1; end
end

for q = 1:numel(levels), levels(q).L_used = L_used; end

% ---- diagonal recovery with Rademacher probes, as in ADAPTIVE_PEELING ----
if L_used == 0
    leaf_size = N; num_blocks = 1;
else
    leaf_size = N / 2^L_used; num_blocks = 2^L_used;
end
if leaf_size > opts.max_leaf_size
    error('adaptive_peeling_general:leafSize', ...
        'Leaf size %d exceeds max_leaf_size %d.', leaf_size, opts.max_leaf_size);
end
if L_used == 0
    warning('adaptive_peeling_general:uncompressedLeaf', ...
        'No HODLR level was accepted for N=%d. Returning one dense N-by-N leaf.', N);
end
sign_vectors = 2*(rand(leaf_size,num_blocks) > 0.5) - 1;
diagonal_blocks = cell(num_blocks,1);
for b = 1:num_blocks, diagonal_blocks{b} = zeros(leaf_size); end
for first = 1:blocksize:leaf_size
    columns = first:min(first+blocksize-1,leaf_size);
    width = numel(columns);
    P = spalloc(N,width,num_blocks*width);
    for b = 1:num_blocks
        rows = (b-1)*leaf_size+columns;
        P(rows,:) = spdiags(sign_vectors(columns,b),0,width,width);
    end
    S = residual_apply(P);
    for b = 1:num_blocks
        rows = (b-1)*leaf_size+(1:leaf_size);
        diagonal_blocks{b}(:,columns) = S(rows,:).*sign_vectors(columns,b)';
    end
end

H = struct('format','peeling_hodlr_general','N',N,'levels',levels, ...
    'diagonal_blocks',{diagonal_blocks},'leaf_size',leaf_size,'L_used',L_used);
matvec_count.total = matvec_count.forward+matvec_count.transpose;
info.matvecs = matvec_count;
info.accepted_depth = L_used;

% ======================= nested helpers ===================================
    function Y = counted_forward(X)
        matvec_count.forward = matvec_count.forward+size(X,2);
        Y = matvec(X);
    end

    function Y = counted_transpose(X)
        matvec_count.transpose = matvec_count.transpose+size(X,2);
        Y = matvec_t(X);
    end

    function record_level(rk, err, lev, acc, reason)
        info.levels = [info.levels, struct('level',lev,'rank',rk, ...
            'error_estimate',err,'accepted',acc,'stop_reason',reason)];
    end
end

function Om = structured_gaussian(N, s, blocks, b)
% Gaussian entries on the listed row blocks, zero elsewhere.
    Om = zeros(N, b);
    for blk = blocks
        rows = (blk-1)*s + (1:s);
        Om(rows,:) = randn(s, b);
    end
end

function Y = mask_rows(X, s, blocks)
% Keep the listed row blocks of X, zero the others.
    Y = zeros(size(X));
    for blk = blocks
        rows = (blk-1)*s + (1:s);
        Y(rows,:) = X(rows,:);
    end
end

function [Q_total, W_total, V_total] = init_block_bases(Y, s, blocks, b, N)
% Thin Householder QR of each listed row block of Y (same arithmetic as
% ADAPTIVE_PEELING); returns the stacked orthonormal bases Q = I - W*V' and
% the factors W and V.
    Q_total = zeros(N, b); W_total = zeros(N, b); V_total = zeros(N, b);
    for blk = blocks
        rows = (blk-1)*s + (1:s);
        sample_block = Y(rows,:);
        [m,n] = size(sample_block);
        [V,~] = qr_householder(sample_block);
        Yh = cell2mat(V(1));
        W  = 2*cell2mat(V(1));
        for j = 2:b
            v = [zeros(j-1,1); cell2mat(V(j))];
            z = 2*v - 2*W*(Yh'*v);
            W = [W z]; Yh = [Yh v]; %#ok<AGROW>
        end
        Q = eye(m,n) - W*(Yh'*eye(m,n));
        Q_total(rows,:) = Q; W_total(rows,:) = W; V_total(rows,:) = Yh;
    end
end

function [Q_new, W_new, V_new] = extend_block_bases(W_total, V_total, T, s, blocks, r_old, b, N)
% Append b orthonormal columns per listed block from the sample T, keeping
% the existing reflectors (same arithmetic as ADAPTIVE_PEELING).
    Q_new = zeros(N, b); W_new = zeros(N, r_old + b); V_new = zeros(N, r_old + b);
    for blk = blocks
        rows = (blk-1)*s + (1:s);
        sample_block = T(rows,:);
        [m,ni] = size(sample_block);
        residual_block = sample_block - V_total(rows,:) * (W_total(rows,:)' * sample_block);
        [V,~] = qr_householder(residual_block(r_old+1:end,:));
        Wi = W_total(rows,:); Yi = V_total(rows,:);
        for j = 1:b
            v = [zeros(j-1+r_old,1); cell2mat(V(j))];
            z = 2*(v - Wi*(Yi'*v));
            Wi = [Wi z]; Yi = [Yi v]; %#ok<AGROW>
        end
        Qi = eye(m, r_old + ni);
        Qi = Qi(:, r_old+1:end);
        Qi = Qi - Wi*(Yi'*Qi);
        Q_new(rows,:) = Qi; W_new(rows,:) = Wi; V_new(rows,:) = Yi;
    end
end
