function [H_rec, info] = recompress_peeling(H, X, AX, tol)
%RECOMPRESS_PEELING Reduce the ranks of a symmetric peeling approximation.
%   H_rec = RECOMPRESS_PEELING(H, X, AX, tol) truncates the stored sibling
%   blocks of the approximation H returned by ADAPTIVE_PEELING (or
%   FIXED_RANK_PEELING) so that the relative error still meets the
%   tolerance tol. Adaptive peeling adds columns in blocks, and its error
%   is often well below the tolerance, so the stored ranks are larger than
%   needed. The leaves are not changed.
%
%   Input:
%     H   : approximation in the 'peeling_hodlr' format
%     X   : N-by-k Gaussian matrix drawn independently of the construction
%           (the paper uses k = 20)
%     AX  : the products A*X with the original matrix (k matvecs)
%     tol : relative tolerance, usually the one given to ADAPTIVE_PEELING
%
%   Method. The sample gives the error estimate of the construction,
%       e0 = ||AX - H*X||_F / ||AX||_F .
%   Every sibling block is stored as Q*B' with orthonormal Q, so one thin QR
%   of B and a small SVD give its singular values. All sibling blocks of a
%   level keep the same rank. Lowering the rank of a level by one discards
%   one singular component of each of its blocks. The routine repeatedly
%   lowers the rank of the level whose next component has the smallest
%   energy, for as long as the discarded energy stays within the budget
%       (tol^2 - e0^2) * ||H||_F^2 ,
%   where ||H||_F is the norm of the approximation, computed from the
%   singular values and the leaves. The factors are then rewritten in
%   truncated SVD form. If e0 >= tol, nothing is truncated.
%
%   After the estimate e0, the truncation is deterministic. The budget is a
%   practical rule and not a guarantee: check the result with a new
%   Gaussian matrix that was used neither here nor in the construction.
%
%   Output:
%     H_rec : approximation with the reduced ranks, same format as H
%     info  : struct with fields e0, norm_estimate (||H||_F), budget and
%             dropped (both relative to ||H||_F^2), ranks_before,
%             ranks_after, and components (number of rank reductions)
    if ~isstruct(H) || ~isfield(H,'format') || ~strcmp(H.format,'peeling_hodlr')
        error('recompress_peeling:representation', ...
            'Expected the structure returned by adaptive_peeling.');
    end
    N = H.N;
    if size(X,1) ~= N || ~isequal(size(X),size(AX))
        error('recompress_peeling:dimension','X and AX must be N-by-k with N = %d.',N);
    end
    LEVELS = H.levels;
    L = numel(LEVELS);
    normHX2 = norm(AX,'fro')^2;
    e0 = norm(AX - apply_peeling_approximation(H,X),'fro')^2 / normHX2;   % relative squared error
    % Singular values of every pair, and the truncated-SVD factors.
    sig = cell(L,1); U1 = cell(L,1); U2 = cell(L,1); S = cell(L,1); offdiag2 = 0;
    for ell = 1:L
        lev = LEVELS(ell); s = lev.size(1); r = size(lev.fullQ,2); np = lev.nb/2;
        sig{ell} = zeros(np,r); U1{ell} = cell(np,1); U2{ell} = cell(np,1); S{ell} = cell(np,1);
        for p = 1:np
            left = (2*p-2)*s+(1:s); right = (2*p-1)*s+(1:s);
            % Q has orthonormal columns (Householder construction), so one
            % thin QR of the coefficient factor suffices: Q B' = Q R2' Q2'.
            Q1 = lev.fullQ(left,:); [Q2,R2] = qr(lev.fullHQ(right,:),0);
            [U,Sg,V] = svd(R2',0);
            sig{ell}(p,:) = diag(Sg)';
            U1{ell}{p} = Q1*U; U2{ell}{p} = Q2*V; S{ell}{p} = diag(Sg);
        end
        offdiag2 = offdiag2 + 2*sum(sig{ell}(:).^2);   % both orientations
    end
    leaf2 = sum(cellfun(@(D) norm(D,'fro')^2, H.diagonal_blocks));
    H2 = offdiag2 + leaf2;                              % ||H||_F^2 of the approximation
    budget = tol^2 - e0;                                % relative squared energy that may be dropped
    ranks_before = arrayfun(@(v) size(v.fullQ,2),LEVELS);
    info = struct('e0',sqrt(e0),'norm_estimate',sqrt(H2),'budget',budget, ...
        'ranks_before',ranks_before,'ranks_after',ranks_before,'dropped',0,'components',0);
    if L == 0 || budget <= 0
        H_rec = H;
        return;
    end
    % Greedy choice: drop the cheapest trailing level-component while the budget allows.
    ranks = ranks_before;
    used = 0; ncomp = 0;
    while true
        best = 0; bestcost = Inf;
        for ell = 1:L
            j = ranks(ell);
            if j <= 0, continue; end
            cost = 2*sum(sig{ell}(:,j).^2) / H2;        % both orientations of every pair
            if cost < bestcost, bestcost = cost; best = ell; end
        end
        if best == 0 || used + bestcost > budget, break; end
        used = used + bestcost; ranks(best) = ranks(best) - 1; ncomp = ncomp + 1;
    end
    % Rewrite the factors in truncated SVD form with the level-uniform ranks.
    for ell = 1:L
        lev = LEVELS(ell); s = lev.size(1); np = lev.nb/2; kk = ranks(ell);
        fullQ = zeros(N,kk,'like',lev.fullQ); fullHQ = zeros(N,kk,'like',lev.fullHQ);
        for p = 1:np
            left = (2*p-2)*s+(1:s); right = (2*p-1)*s+(1:s);
            Uk = U1{ell}{p}(:,1:kk); Vk = U2{ell}{p}(:,1:kk); sk = S{ell}{p}(1:kk)';
            fullQ(left,:)   = Uk;              fullHQ(right,:) = Vk .* sk;   % block (left,right) = Uk * diag(sk) * Vk'
            fullQ(right,:)  = Vk;              fullHQ(left,:)  = Uk .* sk;   % transpose, same convention
        end
        LEVELS(ell).fullQ = fullQ; LEVELS(ell).fullHQ = fullHQ; LEVELS(ell).rank = kk;
    end
    H_rec = H; H_rec.levels = LEVELS;
    info.ranks_after = ranks; info.dropped = used; info.components = ncomp;
end
