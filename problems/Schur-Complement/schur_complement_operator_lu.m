function [matvec_S, matvec_S_t] = schur_complement_operator_lu(A, I1, I2, I3)
%SCHUR_COMPLEMENT_OPERATOR_LU Matrix-free Schur complement and its transpose
% for a general (nonsymmetric) sparse matrix, using sparse LU of the
% interior blocks: S = A33 - A31*A11^{-1}*A13 - A32*A22^{-1}*A23.
    A11 = A(I1,I1); A13 = A(I1,I3); A31 = A(I3,I1); A33 = A(I3,I3);
    A22 = A(I2,I2); A23 = A(I2,I3); A32 = A(I3,I2);
    [L1,U1,P1,Q1] = lu(A11);
    [L2,U2,P2,Q2] = lu(A22);
    matvec_S   = @apply_S;
    matvec_S_t = @apply_S_t;
    function Y = apply_S(X)
        Y = A33*X - A31*(Q1*(U1\(L1\(P1*(A13*X))))) - A32*(Q2*(U2\(L2\(P2*(A23*X)))));
    end
    function Y = apply_S_t(X)
        % S' = A33' - A13'*A11^{-T}*A31' - A23'*A22^{-T}*A32'
        Y = A33'*X - A13'*(P1'*(L1'\(U1'\(Q1'*(A31'*X))))) - A23'*(P2'*(L2'\(U2'\(Q2'*(A32'*X)))));
    end
end
