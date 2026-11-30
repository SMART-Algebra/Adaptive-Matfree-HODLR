function problem = make_cd_schur_operator(opts)
%MAKE_CD_SCHUR_OPERATOR Nonsymmetric convection-diffusion Schur complement.
% The Poisson stencil of MAKE_SCHUR_OPERATOR plus the centered-difference
% convection term peclet*(d/dx + d/dy [+ d/dz]) on the same grid, with the
% same separator. Sparse LU factors of the two subdomain blocks give the
% products with the Schur complement and with its transpose.
% opts.dimension: 2 (default) or 3.
%   2D: opts.nx (odd, default 51), opts.ny (default 2^12), opts.peclet (0.5).
%   3D: opts.nx (odd, default 51), opts.ny = opts.nz (default 64),
%       opts.leaf_size (largest group of the kd-tree ordering of the
%       separator, default 16), opts.peclet (0.5).
% Returns matvec, matvec_transpose (both in kd-tree order for 3D), size,
% index_sets, permutation, and the sparse matrix A in grid order.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'dimension') || isempty(opts.dimension), opts.dimension = 2; end
    if ~isfield(opts,'peclet') || isempty(opts.peclet), opts.peclet = 0.5; end
    if ~isfield(opts,'nx') || isempty(opts.nx), opts.nx = 51; end
    switch opts.dimension
        case 2
            if ~isfield(opts,'ny') || isempty(opts.ny), opts.ny = 2^12; end
            [A, I1, I2, I3] = convection_diffusion_2d_matrix(opts.nx, opts.ny, opts.peclet);
            [mv, mvt] = schur_complement_operator_lu(A, I1, I2, I3);
            problem.name = sprintf('2D convection-diffusion Schur complement (Pe=%g)', opts.peclet);
            problem.problem_name = 'cd_2d_Schur';
            problem.permutation = (1:numel(I3)).';
            problem.ny = opts.ny; problem.nz = [];
        case 3
            if ~isfield(opts,'ny') || isempty(opts.ny), opts.ny = 64; end
            if ~isfield(opts,'nz') || isempty(opts.nz), opts.nz = opts.ny; end
            if ~isfield(opts,'leaf_size') || isempty(opts.leaf_size), opts.leaf_size = 16; end
            [A, I1, I2, I3] = convection_diffusion_3d_matrix(opts.nx, opts.ny, opts.nz, opts.peclet);
            [mv_nat, mvt_nat] = schur_complement_operator_lu(A, I1, I2, I3);
            coords = separator_coordinates_3d(opts.ny, opts.nz);
            perm = kd_tree_permutation(coords, opts.leaf_size);
            mv  = @(X) apply_permuted_operator(mv_nat,  X, perm);
            mvt = @(X) apply_permuted_operator(mvt_nat, X, perm);
            problem.name = sprintf('3D convection-diffusion Schur complement, kd-tree order (Pe=%g)', opts.peclet);
            problem.problem_name = 'cd_3d_Schur';
            problem.permutation = perm;
            problem.coords = coords;
            problem.ny = opts.ny; problem.nz = opts.nz; problem.leaf_size = opts.leaf_size;
        otherwise
            error('opts.dimension must be 2 or 3.');
    end
    problem.dimension = opts.dimension;
    problem.size = numel(I3);
    problem.matvec = mv;
    problem.matvec_transpose = mvt;
    problem.nx = opts.nx; problem.peclet = opts.peclet;
    problem.index_sets = struct('I1',I1,'I2',I2,'I3',I3);
    problem.A = A;
end
