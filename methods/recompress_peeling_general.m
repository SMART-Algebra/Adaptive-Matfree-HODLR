function [H_rec, info] = recompress_peeling_general(H, X, AX, tol)
%RECOMPRESS_PEELING_GENERAL Reduce the ranks of a general peeling approximation.
%   H_rec = RECOMPRESS_PEELING_GENERAL(H, X, AX, tol) is RECOMPRESS_PEELING
%   for the approximation H returned by ADAPTIVE_PEELING_GENERAL.
%
%   Each sibling pair with index sets I (left) and J (right) stores its two
%   orientations separately,
%       A(I,J) ~ fullQ_LR(I,:)*fullHTQ_LR(J,:)',
%       A(J,I) ~ fullQ_RL(J,:)*fullHTQ_RL(I,:)',
%   and all blocks of a level share one column count. Lowering the rank of a
%   level by one discards one singular component of every block of the
%   level, in both orientations. The routine repeatedly lowers the rank of
%   the level whose next component has the smallest energy, for as long as
%   the discarded energy stays within the budget (tol^2 - e0^2)*||H||_F^2.
%   Here e0 = ||AX - H*X||_F / ||AX||_F is the error estimate of the
%   construction, and ||H||_F is the norm of the approximation. Each
%   orientation is rewritten in truncated SVD form. The leaves are not
%   changed.
%
%   Input:
%     H   : approximation in the 'peeling_hodlr_general' format
%     X   : N-by-k Gaussian matrix drawn independently of the construction
%     AX  : the products A*X with the original matrix
%     tol : relative tolerance
%
%   Output:
%     H_rec : approximation with the reduced ranks, same format as H
%     info  : struct with fields e0, norm_estimate, budget, dropped,
%             ranks_before, ranks_after, components (see RECOMPRESS_PEELING)
    if ~isstruct(H) || ~isfield(H,'format') || ~strcmp(H.format,'peeling_hodlr_general')
        error('recompress_peeling_general:representation', ...
            'Expected the structure returned by adaptive_peeling_general.');
    end
    N = H.N;
    if size(X,1) ~= N || ~isequal(size(X),size(AX))
        error('recompress_peeling_general:dimension','X and AX must be N-by-k with N = %d.',N);
    end
    LEVELS = H.levels; L = numel(LEVELS);
    normHX2 = norm(AX,'fro')^2;
    e0 = norm(AX - apply_peeling_approximation_general(H,X),'fro')^2 / normHX2;
    names = {'fullQ_LR','fullHTQ_LR'; 'fullQ_RL','fullHTQ_RL'};   % orientation: basis rows, coefficient rows
    sig = cell(L,1); F = cell(L,1); offdiag2 = 0;
    for ell = 1:L
        lev = LEVELS(ell); s = lev.size(1); r = size(lev.fullQ_LR,2); np = lev.nb/2;
        sig{ell} = zeros(2*np,r); F{ell} = cell(np,2);
        for p = 1:np
            left = (2*p-2)*s+(1:s); right = (2*p-1)*s+(1:s);
            rows = {left,right; right,left};               % LR: basis on left rows, coefficients on right rows
            for o = 1:2
                % The basis factor has orthonormal columns (Householder
                % construction), so one thin QR of the coefficient factor suffices.
                Q1 = lev.(names{o,1})(rows{o,1},:); [Q2,R2] = qr(lev.(names{o,2})(rows{o,2},:),0);
                [U,Sg,V] = svd(R2',0);
                sig{ell}(2*p-2+o,:) = diag(Sg)';
                F{ell}{p,o} = struct('U',Q1*U,'V',Q2*V,'s',diag(Sg)');
            end
        end
        offdiag2 = offdiag2 + sum(sig{ell}(:).^2);
    end
    leaf2 = sum(cellfun(@(D) norm(D,'fro')^2, H.diagonal_blocks));
    H2 = offdiag2 + leaf2;                                  % ||H||_F^2 of the approximation
    budget = tol^2 - e0;
    before = arrayfun(@(v) size(v.fullQ_LR,2),LEVELS);
    info = struct('e0',sqrt(e0),'norm_estimate',sqrt(H2),'budget',budget, ...
        'ranks_before',before,'ranks_after',before,'dropped',0,'components',0);
    if L == 0 || budget <= 0
        H_rec = H;
        return;
    end
    ranks = before; used = 0; ncomp = 0;
    while true
        best = 0; bestcost = Inf;
        for ell = 1:L
            j = ranks(ell);
            if j <= 0, continue; end
            cost = sum(sig{ell}(:,j).^2) / H2;
            if cost < bestcost, bestcost = cost; best = ell; end
        end
        if best == 0 || used + bestcost > budget, break; end
        used = used + bestcost; ranks(best) = ranks(best) - 1; ncomp = ncomp + 1;
    end
    for ell = 1:L
        lev = LEVELS(ell); s = lev.size(1); np = lev.nb/2; kk = ranks(ell);
        new = struct('fullQ_LR',zeros(N,kk),'fullHTQ_LR',zeros(N,kk),'fullQ_RL',zeros(N,kk),'fullHTQ_RL',zeros(N,kk));
        for p = 1:np
            left = (2*p-2)*s+(1:s); right = (2*p-1)*s+(1:s);
            f = F{ell}{p,1}; new.fullQ_LR(left,:)  = f.U(:,1:kk); new.fullHTQ_LR(right,:) = f.V(:,1:kk) .* f.s(1:kk);
            f = F{ell}{p,2}; new.fullQ_RL(right,:) = f.U(:,1:kk); new.fullHTQ_RL(left,:)  = f.V(:,1:kk) .* f.s(1:kk);
        end
        for nm = fieldnames(new)', LEVELS(ell).(nm{1}) = new.(nm{1}); end
        LEVELS(ell).rank = kk;
    end
    H_rec = H; H_rec.levels = LEVELS;
    info.ranks_after = ranks; info.dropped = used; info.components = ncomp;
end
