function problem = create_problem(problem_name, opts)
%CREATE_PROBLEM Create one of the matrix-free test problems of the paper.
%   problem = CREATE_PROBLEM(name, opts) returns a struct with at least
%     problem.matvec           : handle, matvec(X) = A*X
%     problem.matvec_transpose : handle, matvec_transpose(X) = A'*X
%     problem.size             : matrix size N
%   The matrix is in an ordering in which its off-diagonal blocks are
%   compressible, so the handles can be passed to ADAPTIVE_PEELING directly.
%
%   Names (case-insensitive) and the main options, with defaults:
%     '2d_Schur'           Schur complement of the 2D Poisson problem on an
%                          nx-by-ny grid (nx = 51, ny = 4096); N = ny
%     '3d_Schur'           Schur complement of the 3D Poisson problem on an
%                          nx-by-ny-by-nz grid (51, 64, 64), separator in
%                          kd-tree order with groups of leaf_size (16);
%                          N = ny*nz
%     '3d_ConvDiff_Schur'  the same for the nonsymmetric convection-diffusion
%                          problem with Peclet number peclet (0.5)
%     'Hessian'            data-misfit Hessian of a 2D source inversion,
%                          num_elements (63) cells per side, kd-tree order
%                          with groups of leaf_size (16); N = (num_elements+1)^2
%   See MAKE_SCHUR_OPERATOR, MAKE_CD_SCHUR_OPERATOR, and
%   MAKE_HESSIAN_OPERATOR for all options and output fields.

    if nargin < 2
        opts = struct();
    end
    if nargin < 1 || isempty(problem_name)
        error('create_problem:name', ...
            'Specify a problem: 2d_Schur, 3d_Schur, 3d_ConvDiff_Schur, or Hessian.');
    end

    name = lower(strrep(strrep(char(problem_name), '-', '_'), ' ', '_'));

    switch name
        case {'2d_schur', 'schur_2d'}
            problem = make_schur_operator('2d_schur', opts);

        case {'3d_schur', 'schur_3d'}
            problem = make_schur_operator('3d_schur', opts);

        case {'3d_convdiff_schur', 'convdiff_3d_schur'}
            opts.dimension = 3;
            problem = make_cd_schur_operator(opts);

        case 'hessian'
            problem = make_hessian_operator(opts);
            problem.problem_name = 'Hessian';

        otherwise
            error('create_problem:name', 'Unknown problem name "%s".', problem_name);
    end
end
