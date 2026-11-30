function [A, I1, I2, I3] = convection_diffusion_2d_matrix(nx, ny, peclet)
%CONVECTION_DIFFUSION_2D_MATRIX Nonsymmetric 2D test matrix and separator.
% Five-point Laplacian (unscaled stencil [-1 2 -1] in each direction) plus a
% central-difference convection term peclet*(Dx + Dy), Dx = [-1 0 1]/2.
% The matrix is nonsymmetric for peclet ~= 0 and remains diagonally dominant
% for |peclet| <= 1. Grid layout and the separator sets I1/I2/I3 follow
% POISSON_2D_MATRIX: I3 is the middle column block of size ny.
    if nargin < 3, peclet = 0.5; end
    Lx = spdiags(repmat([-1 2 -1], nx, 1), -1:1, nx, nx);
    Ly = spdiags(repmat([-1 2 -1], ny, 1), -1:1, ny, ny);
    Dx = spdiags(repmat([-1 0 1]/2, nx, 1), -1:1, nx, nx);
    Dy = spdiags(repmat([-1 0 1]/2, ny, 1), -1:1, ny, ny);
    A = kron(Lx, speye(ny)) + kron(speye(nx), Ly) ...
      + peclet*(kron(Dx, speye(ny)) + kron(speye(nx), Dy));
    block_size = ny;
    left_blocks = (nx - 1) / 2;
    I1 = 1:(left_blocks * block_size);
    I3 = left_blocks * block_size + (1:block_size);
    I2 = I1 + (left_blocks + 1) * block_size;
end
