function [A, I1, I2, I3] = poisson_3d_matrix(nx, ny, nz)
%POISSON_3D_MATRIX
% Build the sparse 3D Poisson matrix and the index partition used for
% Schur complement elimination.
%
% Input:
%   nx : number of grid points in the x-direction; must be odd
%   ny : number of grid points in the y-direction
%   nz : number of grid points in the z-direction
%
% Output:
%   A        : sparse 3D Poisson matrix on an nx-by-ny-by-nz grid
%   I1, I2   : indices of the left and right subdomains
%   I3       : indices of the middle yz-separator

    Lx = spdiags(repmat([-1 2 -1], nx, 1), -1:1, nx, nx);
    Ly = spdiags(repmat([-1 2 -1], ny, 1), -1:1, ny, ny);
    Lz = spdiags(repmat([-1 2 -1], nz, 1), -1:1, nz, nz);

    Ix = speye(nx);
    Iy = speye(ny);
    Iz = speye(nz);

    A = kron(Ix, kron(Iy, Lz)) + ...
        kron(Ix, kron(Ly, Iz)) + ...
        kron(Lx, kron(Iy, Iz));

    block_size = ny * nz;
    left_blocks = (nx - 1) / 2;

    I1 = 1:(left_blocks * block_size);
    I3 = left_blocks * block_size + (1:block_size);
    I2 = I1 + (left_blocks + 1) * block_size;
end
