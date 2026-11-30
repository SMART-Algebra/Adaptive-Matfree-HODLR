function [A, I1, I2, I3] = poisson_2d_matrix(nx, ny)
%POISSON_2D_MATRIX
% Build the sparse 2D Poisson matrix and the index partition used for
% Schur complement elimination.
%
% Input:
%   nx : number of grid points in the x-direction; must be odd
%   ny : number of grid points in the y-direction
%
% Output:
%   A        : sparse 2D Poisson matrix on an nx-by-ny grid
%   I1, I2   : indices of the left and right subdomains
%   I3       : indices of the middle separator

    Lx = spdiags(repmat([-1 2 -1], nx, 1), -1:1, nx, nx);
    Ly = spdiags(repmat([-1 2 -1], ny, 1), -1:1, ny, ny);

    A = kron(Lx, speye(ny)) + kron(speye(nx), Ly);

    block_size = ny;
    left_blocks = (nx - 1) / 2;

    I1 = 1:(left_blocks * block_size);
    I3 = left_blocks * block_size + (1:block_size);
    I2 = I1 + (left_blocks + 1) * block_size;
end
