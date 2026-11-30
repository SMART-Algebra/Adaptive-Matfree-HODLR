function [M, M_rhs, S, coords, dirichlet_dofs] = ...
    assemble_hessian_fem_matrices(num_elements, kappa, reaction)
%ASSEMBLE_HESSIAN_FEM_MATRICES
% Assemble P1 finite-element matrices for the advection-diffusion Hessian
% problem on a uniform triangulation of the unit square.
%
% The weak state operator is
%
%   int kappa grad(u).grad(v) dx
% + int (x,y).grad(u) v dx
% + int reaction u v dx.
%
% Strong Dirichlet conditions are imposed on y = 0 and y = 1 by zeroing the
% corresponding state-equation rows and setting unit diagonal entries.

    n = num_elements;
    h = 1 / n;
    n_side = n + 1;
    N = n_side^2;

    [Xgrid, Ygrid] = ndgrid(0:h:1, 0:h:1);
    coords = [Xgrid(:), Ygrid(:)];

    max_nnz = 18 * n^2;
    rows = zeros(max_nnz, 1);
    cols = zeros(max_nnz, 1);
    vals_M = zeros(max_nnz, 1);
    vals_K = zeros(max_nnz, 1);
    vals_A = zeros(max_nnz, 1);
    ptr = 0;

    for j = 1:n
        for i = 1:n
            n1 = node_id(i,     j,     n_side);
            n2 = node_id(i + 1, j,     n_side);
            n3 = node_id(i,     j + 1, n_side);
            n4 = node_id(i + 1, j + 1, n_side);

            % Uniform diagonal from lower-left to upper-right.
            elem1 = [n1, n2, n4];
            elem2 = [n1, n4, n3];

            [rows, cols, vals_M, vals_K, vals_A, ptr] = add_element( ...
                elem1, coords, kappa, rows, cols, vals_M, vals_K, vals_A, ptr);

            [rows, cols, vals_M, vals_K, vals_A, ptr] = add_element( ...
                elem2, coords, kappa, rows, cols, vals_M, vals_K, vals_A, ptr);
        end
    end

    rows = rows(1:ptr);
    cols = cols(1:ptr);
    vals_M = vals_M(1:ptr);
    vals_K = vals_K(1:ptr);
    vals_A = vals_A(1:ptr);

    M = sparse(rows, cols, vals_M, N, N);
    K = sparse(rows, cols, vals_K, N, N);
    A = sparse(rows, cols, vals_A, N, N);

    S = K + A + reaction * M;

    dirichlet_dofs = find(abs(coords(:, 2)) < 1e-14 | abs(coords(:, 2) - 1) < 1e-14);

    % M_rhs is the mass matrix with Dirichlet rows zeroed.
    M_rhs = M;
    M_rhs(dirichlet_dofs, :) = 0;

    % Enforce zero Dirichlet rows with unit diagonal entries.
    S(dirichlet_dofs, :) = 0;
    S = S + sparse(dirichlet_dofs, dirichlet_dofs, 1, N, N);
end

function id = node_id(i, j, n_side)
%NODE_ID
% Return the global node index for one-based grid indices (i,j).

    id = i + (j - 1) * n_side;
end

function [rows, cols, vals_M, vals_K, vals_A, ptr] = add_element( ...
    elem, coords, kappa, rows, cols, vals_M, vals_K, vals_A, ptr)
%ADD_ELEMENT
% Add local P1 mass, diffusion, and advection matrices.

    xy = coords(elem, :);
    x1 = xy(1, 1); y1 = xy(1, 2);
    x2 = xy(2, 1); y2 = xy(2, 2);
    x3 = xy(3, 1); y3 = xy(3, 2);

    area = det([x2 - x1, y2 - y1; x3 - x1, y3 - y1]) / 2;

    if area <= 0
        error('Encountered a nonpositively oriented element.');
    end

    grad_phi = [y2 - y3, x3 - x2;
                y3 - y1, x1 - x3;
                y1 - y2, x2 - x1] / (2 * area);

    Mloc = area / 12 * [2 1 1; 1 2 1; 1 1 2];
    Kloc = kappa * area * (grad_phi * grad_phi');
    Aloc = zeros(3, 3);

    % Degree-2 quadrature for the linear advection coefficient times
    % the linear test function.
    bary = [1/6 1/6 2/3;
            1/6 2/3 1/6;
            2/3 1/6 1/6];

    for q = 1:3
        phi = bary(q, :).';
        xq = phi' * xy(:, 1);
        yq = phi' * xy(:, 2);
        velocity = [xq, yq];

        for i = 1:3
            for j = 1:3
                Aloc(i, j) = Aloc(i, j) + ...
                    (area / 3) * dot(velocity, grad_phi(j, :)) * phi(i);
            end
        end
    end

    for i = 1:3
        for j = 1:3
            ptr = ptr + 1;
            rows(ptr) = elem(i);
            cols(ptr) = elem(j);
            vals_M(ptr) = Mloc(i, j);
            vals_K(ptr) = Kloc(i, j);
            vals_A(ptr) = Aloc(i, j);
        end
    end
end
