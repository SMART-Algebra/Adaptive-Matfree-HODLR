function value = exact_error(A, norm_A, apply_approximation)
%EXACT_ERROR Relative Frobenius-norm error ||A - Ht||_F / ||A||_F of an
%   approximation given by a handle that applies it to a block of vectors.
    N = size(A,1);
    value = norm(A-apply_approximation(eye(N)),'fro')/norm_A;
end
