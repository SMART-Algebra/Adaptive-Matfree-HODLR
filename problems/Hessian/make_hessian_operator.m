function problem = make_hessian_operator(opts)
%MAKE_HESSIAN_OPERATOR Matrix-free data-misfit Hessian of a 2D source inversion.
%   problem = MAKE_HESSIAN_OPERATOR(opts) sets up the test problem of the
%   paper: infer the source m of the advection-diffusion-reaction equation
%       -kappa*Laplace(u) + (x,y).grad(u) + reaction*u = m   on (0,1)^2
%   from point observations of the state u.
%
%   Discretization:
%     - continuous linear elements on a uniform triangulation of the unit
%       square with num_elements cells per side (each cell is split along
%       its lower-left to upper-right diagonal);
%     - zero Dirichlet data on y = 0 and y = 1, zero normal derivative on
%       x = 0 and x = 1;
%     - observations at num_obs_side^2 points on a uniform grid over
%       [0.001,0.999]^2;
%     - noise standard deviation sigma = noise_level*||y_true||_2/sqrt(#obs),
%       where y_true are the observations of the state for the source
%       m_true(x,y) = 0.5*exp(-((x-0.3)^2+(y-0.75)^2)/0.02).
%
%   The operator is the mass-scaled Hessian
%       H = sigma^(-2) * L^(-1) * F' * F * L^(-T),
%   where F = B*S^(-1)*M_rhs maps a source to the observations, M = L*L' is
%   the Cholesky factorization of the mass matrix in mesh order, and S is
%   the state matrix. One product with H uses two sparse triangular solves
%   and one forward and one adjoint solve with the stored LU factors of S.
%   The dense Hessian is never formed. H is symmetric positive semidefinite.
%
%   opts (all optional):
%     num_elements (63)    cells per side; N = (num_elements+1)^2
%     num_obs_side (num_elements+1)
%     kappa (1e-2), reaction (0.5), noise_level (1e-2)
%     use_kdtree (true)    order the nodes by kd-tree bisection
%     leaf_size (16)       largest group of the kd-tree ordering
%
%   Output fields: matvec, matvec_transpose (the same handle), size, the
%   permutation of the ordering, coords (mesh order) and coords_ordered,
%   the sparse matrices M, M_rhs, S, B, the factor mass_cholesky, sigma,
%   m_true, u_true, y_true, and the options.

    if nargin < 1
        opts = struct();
    end

    opts = set_default_options(opts);

    [M, M_rhs, S, coords, dirichlet_dofs] = ...
        assemble_hessian_fem_matrices(opts.num_elements, opts.kappa, opts.reaction);

    N = size(M, 1);

    B = point_observation_matrix_2d(coords, opts.num_elements, opts.num_obs_side);

    m_true = true_source_values(coords);
    % Factorize S once (sparse LU with row scaling and fill-reducing column
    % ordering); every forward and adjoint solve reuses the factors.
    [S_fac.L, S_fac.U, S_fac.P, S_fac.Q, S_fac.R] = lu(S);
    u_true = solve_state(S_fac, M_rhs * m_true, false);
    y_true = B * u_true;

    sigma = opts.noise_level * norm(y_true, 2) / sqrt(numel(y_true));

    % Cholesky factor of the mass matrix in mesh order, M = L*L'.
    [L, flag] = chol(M, 'lower');
    if flag ~= 0
        error('make_hessian_operator:massNotPositiveDefinite', ...
            'The mass matrix is not positive definite.');
    end

    matvec_natural = @(X) apply_hessian_natural( ...
        X, L, M_rhs, S_fac, B, sigma);

    if opts.use_kdtree
        permutation = hessian_kd_tree_permutation(coords, opts.leaf_size);
        matvec_H = @(X) apply_permuted_operator_local(matvec_natural, X, permutation);
        coords_ordered = coords(permutation, :);
    else
        permutation = (1:N).';
        matvec_H = matvec_natural;
        coords_ordered = coords;
    end

    problem.name = 'Advection-diffusion Hessian, kd-tree order';
    if ~opts.use_kdtree
        problem.name = 'Advection-diffusion Hessian, natural order';
    end
    problem.matvec = matvec_H;
    problem.matvec_transpose = matvec_H;
    problem.size = N;

    problem.num_elements = opts.num_elements;
    problem.num_obs_side = opts.num_obs_side;
    problem.kappa = opts.kappa;
    problem.reaction = opts.reaction;
    problem.noise_level = opts.noise_level;
    problem.sigma = sigma;

    problem.use_kdtree = opts.use_kdtree;
    problem.leaf_size = opts.leaf_size;
    problem.permutation = permutation;
    problem.coords = coords;
    problem.coords_ordered = coords_ordered;
    problem.dirichlet_dofs = dirichlet_dofs;

    problem.M = M;
    problem.M_rhs = M_rhs;
    problem.S = S;
    problem.B = B;
    problem.mass_cholesky = L;
    problem.m_true = m_true;
    problem.u_true = u_true;
    problem.y_true = y_true;
end

function opts = set_default_options(opts)
%SET_DEFAULT_OPTIONS
% Fill missing Hessian problem options.

    if ~isfield(opts, 'num_elements') || isempty(opts.num_elements)
        opts.num_elements = 63;
    end

    if ~isfield(opts, 'kappa') || isempty(opts.kappa)
        opts.kappa = 1e-2;
    end

    if ~isfield(opts, 'reaction') || isempty(opts.reaction)
        opts.reaction = 0.5;
    end

    if ~isfield(opts, 'noise_level') || isempty(opts.noise_level)
        opts.noise_level = 1e-2;
    end

    if ~isfield(opts, 'num_obs_side') || isempty(opts.num_obs_side)
        opts.num_obs_side = opts.num_elements + 1;
    end

    if ~isfield(opts, 'use_kdtree') || isempty(opts.use_kdtree)
        opts.use_kdtree = true;
    end

    if ~isfield(opts, 'leaf_size') || isempty(opts.leaf_size)
        opts.leaf_size = 16;
    end
end

function Y = apply_hessian_natural(X, L, M_rhs, S_fac, B, sigma)
%APPLY_HESSIAN_NATURAL
% Apply the mass-scaled misfit Hessian in mesh order with the stored LU
% factors of S (forward solve) and their transposes (adjoint solve).

    Z = L' \ X;
    U = solve_state(S_fac, M_rhs * Z, false);
    BU = B * U;
    P = solve_state(S_fac, B' * BU, true);
    Y = (L \ (M_rhs' * P)) / (sigma^2);
end

function X = solve_state(F, Bmat, transposed)
% Solve S X = B (transposed=false) or S' X = B (transposed=true) from the
% factorization P*(R\S)*Q = L*U returned by [L,U,P,Q,R] = lu(S).
    if ~transposed
        X = F.Q * (F.U \ (F.L \ (F.P * (F.R \ Bmat))));
    else
        X = F.R' \ (F.P' * (F.L' \ (F.U' \ (F.Q' * Bmat))));
    end
end

function m_true = true_source_values(coords)
%TRUE_SOURCE_VALUES
% Evaluate the Gaussian source used to set the synthetic data and noise level.

    x = coords(:, 1);
    y = coords(:, 2);

    m_true = 0.5 * exp(-((x - 0.3).^2 + (y - 0.75).^2) / 0.02);
end

function Y = apply_permuted_operator_local(matvec_A, X, permutation)
%APPLY_PERMUTED_OPERATOR_LOCAL
% Apply A(permutation,permutation) without explicitly forming A.

    N = numel(permutation);

    X_natural = zeros(N, size(X, 2));
    X_natural(permutation, :) = X;

    Y_natural = matvec_A(X_natural);
    Y = Y_natural(permutation, :);
end
