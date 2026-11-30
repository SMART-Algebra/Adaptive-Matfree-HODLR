function solve = poisson_box_dst_solver(nx, ny, nz)
%POISSON_BOX_DST_SOLVER Fast direct solver for the 7-point Laplacian on a box.
% Returns a handle solve(B) that computes A \ B for the matrix
%   A = kron(Ix, kron(Iy, Lz)) + kron(Ix, kron(Ly, Iz)) + kron(Lx, kron(Iy, Iz)),
% where Lm = tridiag(-1, 2, -1) of size m (unit spacing, homogeneous Dirichlet
% conditions on all six faces) and the unknowns are ordered with z fastest,
% then y, then x, as in poisson_3d_matrix. Each column of B is a vector of
% length nx*ny*nz. The three 1D operators are diagonalized by the type-I
% discrete sine transform, computed with FFTs of the odd extension, so one
% solve costs O(N log N) operations and O(N) memory; no factorization is
% stored. Sparse Cholesky factors of the subdomain blocks would have fill
% that grows like N^(4/3) in 3D.
    lam = @(m) 2 - 2*cos((1:m)'*pi/(m+1));
    [LZ, LY, LX] = ndgrid(lam(nz), lam(ny), lam(nx));
    inv_eig = 1 ./ (LX + LY + LZ);
    N = nx*ny*nz;
    chunk = max(1, floor(2^24 / N));   % columns per pass: bounds the work arrays to about 2^24 entries
    solve = @apply;
    function X = apply(B)
        k = size(B, 2);
        X = zeros(N, k, 'like', B);
        for first = 1:chunk:k
            cols = first:min(first+chunk-1, k);
            U = reshape(B(:, cols), [nz, ny, nx, numel(cols)]);
            U = dst_dim(U, 1); U = dst_dim(U, 2); U = dst_dim(U, 3);
            U = U .* inv_eig;
            U = dst_dim(U, 1); U = dst_dim(U, 2); U = dst_dim(U, 3);
            X(:, cols) = reshape(U, [N, numel(cols)]) * (8 / ((nx+1)*(ny+1)*(nz+1)));
        end
    end
end

function U = dst_dim(U, d)
% Type-I discrete sine transform along dimension d (unnormalized):
% S_k = sum_j u_j sin(pi j k/(m+1)), computed as -imag(fft(odd extension))/2.
    sz = size(U); m = sz(d);
    perm = 1:ndims(U); perm([1 d]) = [d 1];
    V = permute(U, perm); vs = size(V);
    V = reshape(V, m, []);
    E = [zeros(1, size(V,2)); V; zeros(1, size(V,2)); -V(end:-1:1, :)];
    F = fft(E, [], 1);
    V = -imag(F(2:m+1, :)) / 2;
    U = ipermute(reshape(V, vs), perm);
end
