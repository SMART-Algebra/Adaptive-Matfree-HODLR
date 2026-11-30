function problem = make_schur_operator(problem_name, opts)
%MAKE_SCHUR_OPERATOR Matrix-free Schur complement of a Poisson problem.
%   The Poisson equation is discretized with the five-point (2D) or
%   seven-point (3D) stencil, unit spacing, and homogeneous Dirichlet
%   conditions. The middle grid line (2D) or plane (3D) in the x-direction
%   is the separator I3; it splits the grid into the subdomains I1 and I2.
%   The operator is the Schur complement
%       S = A33 - A31*inv(A11)*A13 - A32*inv(A22)*A23 ,
%   applied with one solve per subdomain. S is never formed.
%
% Input:
%   problem_name : '2d_schur' or '3d_schur'
%   opts         : optional struct
%     2D: nx (51, odd), ny (4096). N = ny. The separator is in grid order.
%         The subdomain solves use sparse Cholesky factors computed once.
%     3D: nx (51, odd), ny (64), nz (ny). N = ny*nz. The separator is
%         ordered by kd-tree bisection of its (y,z) coordinates with groups
%         of at most leaf_size (16) points. The subdomain solves use a fast
%         sine-transform solver (subdomain_solver = 'dst', default) or
%         sparse Cholesky factors ('cholesky'); both give the same operator.
%
% Output:
%   problem      : struct with matvec, matvec_transpose (the same handle),
%                  size, the permutation of the separator, and the index
%                  sets I1, I2, I3 of the grid

    if nargin < 2
        opts = struct();
    end
    if nargin < 1 || isempty(problem_name)
        problem_name = '2d_schur';
    end

    name = lower(strrep(strrep(problem_name, '-', '_'), ' ', '_'));

    switch name
        case {'2d_schur', 'schur_2d'}
            opts = set_default_2d_options(opts);

            [A, I1, I2, I3] = poisson_2d_matrix(opts.nx, opts.ny);
            matvec_S = schur_complement_operator(A, I1, I2, I3);

            problem.name = '2D Poisson Schur complement';
            problem.problem_name = '2d_Schur';
            problem.dimension = 2;
            problem.size = numel(I3);
            problem.matvec = matvec_S;
            problem.matvec_transpose = matvec_S;
            problem.nx = opts.nx;
            problem.ny = opts.ny;
            problem.nz = [];
            problem.leaf_size = [];
            problem.permutation = (1:problem.size).';
            problem.index_sets = struct('I1', I1, 'I2', I2, 'I3', I3);

        case {'3d_schur', 'schur_3d'}
            opts = set_default_3d_options(opts);

            [A, I1, I2, I3] = poisson_3d_matrix(opts.nx, opts.ny, opts.nz);
            % The subdomain solves use the fast sine-transform solver
            % (opts.subdomain_solver = 'dst', default) unless 'cholesky'
            % is requested; both give the same operator.
            if ~isfield(opts,'subdomain_solver') || isempty(opts.subdomain_solver), opts.subdomain_solver = 'dst'; end
            if strcmp(opts.subdomain_solver,'dst')
                box = struct('nx',(opts.nx-1)/2,'ny',opts.ny,'nz',opts.nz);
                matvec_S_natural = schur_complement_operator(A, I1, I2, I3, box);
            else
                matvec_S_natural = schur_complement_operator(A, I1, I2, I3, 'cholesky');
            end

            coords = separator_coordinates_3d(opts.ny, opts.nz);
            permutation = kd_tree_permutation(coords, opts.leaf_size);
            matvec_S = @(X) apply_permuted_operator(matvec_S_natural, X, permutation);

            problem.name = '3D Poisson Schur complement, kd-tree order';
            problem.problem_name = '3d_Schur';
            problem.dimension = 3;
            problem.size = numel(I3);
            problem.matvec = matvec_S;
            problem.matvec_transpose = matvec_S;
            problem.nx = opts.nx;
            problem.ny = opts.ny;
            problem.nz = opts.nz;
            problem.leaf_size = opts.leaf_size;
            problem.permutation = permutation;
            problem.coords = coords;
            problem.index_sets = struct('I1', I1, 'I2', I2, 'I3', I3);

        otherwise
            error('Unknown Schur problem "%s".', problem_name);
    end
end

function opts = set_default_2d_options(opts)
%SET_DEFAULT_2D_OPTIONS
% Defaults for the 2D Schur complement problem.

    if ~isfield(opts, 'nx') || isempty(opts.nx)
        opts.nx = 51;
    end
    if ~isfield(opts, 'ny') || isempty(opts.ny)
        opts.ny = 2^12;
    end
end

function opts = set_default_3d_options(opts)
%SET_DEFAULT_3D_OPTIONS
% Defaults for the 3D Schur complement problem.

    if ~isfield(opts, 'nx') || isempty(opts.nx)
        opts.nx = 51;
    end
    if ~isfield(opts, 'ny') || isempty(opts.ny)
        opts.ny = 64;
    end
    if ~isfield(opts, 'nz') || isempty(opts.nz)
        opts.nz = opts.ny;
    end
    if ~isfield(opts, 'leaf_size') || isempty(opts.leaf_size)
        opts.leaf_size = 16;
    end
end
