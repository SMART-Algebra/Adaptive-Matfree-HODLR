function coords = separator_coordinates_3d(ny, nz)
%SEPARATOR_COORDINATES_3D
% Generate coordinates for the middle yz-separator in poisson_3d_matrix.
%
% The local separator index is ordered as
%   t = (iy - 1)*nz + iz,
% which is consistent with the Kronecker ordering in poisson_3d_matrix.
%
% Input:
%   ny, nz : separator grid dimensions
%
% Output:
%   coords : (ny*nz)-by-2 array with rows [iy, iz]

    coords = zeros(ny * nz, 2);

    t = 0;
    for iy = 1:ny
        for iz = 1:nz
            t = t + 1;
            coords(t, :) = [iy, iz];
        end
    end
end
