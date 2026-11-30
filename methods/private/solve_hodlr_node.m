function X = solve_hodlr_node(node, B)
%SOLVE_HODLR_NODE Solve with one node of a factorized HODLR approximation.
%   X = SOLVE_HODLR_NODE(node, B) solves the system whose matrix is the
%   diagonal block of the approximation that belongs to `node`, a node of
%   the structure built by FACTORIZE_PEELING_APPROXIMATION. A leaf uses its
%   LU factors. Another node solves with its two children and corrects the
%   result with the Sherman-Morrison-Woodbury formula.
    if node.is_leaf
        X = node.U\(node.L\B(node.perm,:));
        return
    end
    n_left = node.left.n;
    Z_left = solve_hodlr_node(node.left,B(1:n_left,:));
    Z_right = solve_hodlr_node(node.right,B(n_left+1:end,:));
    r12 = size(node.Y12,2);
    r21 = size(node.Y21,2);
    if r12+r21 == 0
        X = [Z_left; Z_right];
        return
    end
    rhs = [node.V12'*Z_right; node.V21'*Z_left];
    W = node.KU\(node.KL\rhs(node.Kp,:));
    X = [Z_left-node.Y12*W(1:r12,:); Z_right-node.Y21*W(r12+1:end,:)];
end
