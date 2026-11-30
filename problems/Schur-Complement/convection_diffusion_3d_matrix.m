function [A, I1, I2, I3] = convection_diffusion_3d_matrix(nx, ny, nz, peclet)
%CONVECTION_DIFFUSION_3D_MATRIX Nonsymmetric 3D test matrix and separator.
% Seven-point Laplacian (unscaled [-1 2 -1] stencils) plus a central-difference
% convection term peclet*(Dx + Dy + Dz). Nonsymmetric for peclet ~= 0 and
% diagonally dominant for |peclet| <= 1. Layout and separator sets I1/I2/I3
% follow POISSON_3D_MATRIX: I3 is the middle x-plane of size ny*nz.
    if nargin < 4, peclet = 0.5; end
    Lx = spdiags(repmat([-1 2 -1], nx, 1), -1:1, nx, nx);
    Ly = spdiags(repmat([-1 2 -1], ny, 1), -1:1, ny, ny);
    Lz = spdiags(repmat([-1 2 -1], nz, 1), -1:1, nz, nz);
    Dx = spdiags(repmat([-1 0 1]/2, nx, 1), -1:1, nx, nx);
    Dy = spdiags(repmat([-1 0 1]/2, ny, 1), -1:1, ny, ny);
    Dz = spdiags(repmat([-1 0 1]/2, nz, 1), -1:1, nz, nz);
    Ix = speye(nx); Iy = speye(ny); Iz = speye(nz);
    A = kron(Ix, kron(Iy, Lz)) + kron(Ix, kron(Ly, Iz)) + kron(Lx, kron(Iy, Iz)) ...
      + peclet*(kron(Ix, kron(Iy, Dz)) + kron(Ix, kron(Dy, Iz)) + kron(Dx, kron(Iy, Iz)));
    block_size = ny * nz;
    left_blocks = (nx - 1) / 2;
    I1 = 1:(left_blocks * block_size);
    I3 = left_blocks * block_size + (1:block_size);
    I2 = I1 + (left_blocks + 1) * block_size;
end
