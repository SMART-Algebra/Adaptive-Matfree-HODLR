function F = factorize_peeling_approximation(H)
%FACTORIZE_PEELING_APPROXIMATION Factorize a peeling approximation for direct solves.
%   F = FACTORIZE_PEELING_APPROXIMATION(H) factorizes the HODLR
%   approximation H, so that X = SOLVE_PEELING_APPROXIMATION(F, B) solves
%   H*X = B. H is the structure returned by ADAPTIVE_PEELING,
%   RECOMPRESS_PEELING, or FIXED_RANK_PEELING (symmetric format), or by
%   ADAPTIVE_PEELING_GENERAL or RECOMPRESS_PEELING_GENERAL (general format).
%   The original operator is not needed: the factorization uses the stored
%   factors and leaves only.
%
%   Method. A node of the hierarchy with children 1 and 2 is the matrix
%       [ H1         U12*V12' ]
%       [ U21*V21'   H2       ] ,
%   a block-diagonal matrix plus a matrix of rank r12 + r21. With
%   Y12 = H1\U12 and Y21 = H2\U21, the Sherman-Morrison-Woodbury formula
%   reduces a solve with the node to one solve with each child and one
%   solve with the small matrix
%       K = [ I         V12'*Y21 ]
%           [ V21'*Y12  I        ]
%   of size r12 + r21. The routine applies this from the leaves to the
%   root: it computes an LU factorization of every leaf and, for every
%   node, the matrices Y12, Y21 and an LU factorization of K. This is the
%   recursive solver for HODLR matrices of Ambikasaran and Darve
%   (J. Sci. Comput. 57, 2013).
%
%   Cost. For N-by-N H with ranks at most r, the factorization costs
%   O(r^2 N log^2 N) operations and each right-hand side O(r N log N), plus
%   the dense factorizations of the leaves.
%
%   Limits. The method does not pivot between blocks. It needs every
%   diagonal block of H, at every level, to be nonsingular, and it loses
%   accuracy when one of them is ill-conditioned. Every diagonal block is
%   nonsingular when H is symmetric positive definite. A positive definite
%   matrix A does not guarantee this for H: the approximation error has to
%   be small compared with the smallest eigenvalue of A. F.rcond_min
%   reports the smallest reciprocal condition estimate among the leaves and
%   the small matrices K, and a warning is issued when it is below eps.
%   Check the residual of a solve, and use the factorization as a
%   preconditioner when the residual is not small enough.
%
%   Input:
%     H : struct with format 'peeling_hodlr' or 'peeling_hodlr_general'
%
%   Output:
%     F : struct with fields
%       format        'peeling_hodlr_factorization'
%       N             matrix size
%       source_format format of H
%       root          recursive structure of the nodes. A leaf holds the LU
%                     factors L, U and the row permutation perm of its
%                     dense block. Another node holds its children left
%                     and right, the factors V12, V21, the matrices Y12,
%                     Y21, and the LU factors KL, KU, Kp of K.
%       rcond_min     smallest reciprocal condition estimate (see Limits)
%       storage       entries: numbers stored in F; megabytes: 8 bytes per
%                     entry, with 1 MB = 10^6 bytes
%
%   See also SOLVE_PEELING_APPROXIMATION, ADAPTIVE_PEELING, RECOMPRESS_PEELING.
    if ~isstruct(H) || ~isscalar(H) || ~isfield(H,'format') || ...
            ~any(strcmp(H.format,{'peeling_hodlr','peeling_hodlr_general'}))
        error('factorize_peeling_approximation:representation', ...
            ['Expected the structure returned by adaptive_peeling or ' ...
             'adaptive_peeling_general.']);
    end
    general = strcmp(H.format,'peeling_hodlr_general');
    depth = numel(H.levels);
    if numel(H.diagonal_blocks) ~= 2^depth
        error('factorize_peeling_approximation:representation', ...
            'Expected %d leaves for %d levels, found %d.', ...
            2^depth,depth,numel(H.diagonal_blocks));
    end
    entries = 0;
    rcond_min = Inf;
    root = factor_node(0,1);
    F = struct('format','peeling_hodlr_factorization','N',H.N, ...
        'source_format',H.format,'root',root,'rcond_min',rcond_min, ...
        'storage',struct('entries',entries,'megabytes',8*entries/1e6));
    if ~(rcond_min >= eps)
        warning('factorize_peeling_approximation:illConditioned', ...
            ['A diagonal block of the approximation is singular to working ' ...
             'precision (reciprocal condition estimate %.1e). Solves with ' ...
             'this factorization may be inaccurate.'],rcond_min);
    end

    function node = factor_node(level,block)
    % Factorize node `block` of level `level`. The root is node 1 of level 0,
    % and the children of a node are the nodes 2*block-1 and 2*block of the
    % next level.
        if level == depth
            D = full(H.diagonal_blocks{block});
            [L,U,perm] = lu(D,'vector');
            node = struct('is_leaf',true,'n',size(D,1),'L',L,'U',U,'perm',perm);
            rcond_min = min(rcond_min,rcond(D));
            entries = entries+numel(D);
            return
        end
        left = factor_node(level+1,2*block-1);
        right = factor_node(level+1,2*block);
        stored = H.levels(level+1);
        s = stored.size(1);
        I = (2*block-2)*s+(1:s);                % rows of the left child
        J = (2*block-1)*s+(1:s);                % rows of the right child
        if general
            U12 = stored.fullQ_LR(I,:);  V12 = stored.fullHTQ_LR(J,:);
            U21 = stored.fullQ_RL(J,:);  V21 = stored.fullHTQ_RL(I,:);
        else
            U12 = stored.fullQ(I,:);     V12 = stored.fullHQ(J,:);
            U21 = V12;                   V21 = U12;
        end
        r12 = size(U12,2);
        r21 = size(U21,2);
        Y12 = solve_hodlr_node(left,U12);
        Y21 = solve_hodlr_node(right,U21);
        K = [eye(r12), V12'*Y21; V21'*Y12, eye(r21)];
        [KL,KU,Kp] = lu(K,'vector');
        node = struct('is_leaf',false,'n',left.n+right.n,'left',left,'right',right, ...
            'V12',V12,'V21',V21,'Y12',Y12,'Y21',Y21,'KL',KL,'KU',KU,'Kp',Kp);
        if r12+r21 > 0
            rcond_min = min(rcond_min,rcond(K));
        end
        entries = entries+numel(V12)+numel(V21)+numel(Y12)+numel(Y21)+numel(K);
    end
end
