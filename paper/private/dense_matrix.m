function A = dense_matrix(matvec, N)
%DENSE_MATRIX Form the N-by-N matrix of an operator, 64 columns at a time.
%   Used only for exact errors and other diagnostics of the 4096-by-4096
%   test matrices. The constructions use the matrix-free operators.
    A = zeros(N);
    for first = 1:64:N
        columns = first:min(first+63,N);
        E = zeros(N,numel(columns));
        E(sub2ind(size(E),columns,1:numel(columns))) = 1;
        A(:,columns) = matvec(E);
    end
end
