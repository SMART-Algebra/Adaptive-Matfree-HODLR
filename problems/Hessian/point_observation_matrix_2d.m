function B = point_observation_matrix_2d(coords, num_elements, num_obs_side)
%POINT_OBSERVATION_MATRIX_2D
% Assemble the P1 point-observation matrix on the uniform triangulation.

    n = num_elements;
    h = 1 / n;
    n_side = n + 1;

    grid = linspace(0.001, 0.999, num_obs_side);

    % x varies fastest.
    [Xobs, Yobs] = ndgrid(grid, grid);
    points = [Xobs(:), Yobs(:)];

    num_obs = size(points, 1);

    rows = zeros(3 * num_obs, 1);
    cols = zeros(3 * num_obs, 1);
    vals = zeros(3 * num_obs, 1);
    ptr = 0;

    for q = 1:num_obs
        x = points(q, 1);
        y = points(q, 2);

        i = min(floor(x / h) + 1, n);
        j = min(floor(y / h) + 1, n);

        x0 = (i - 1) * h;
        y0 = (j - 1) * h;

        xi = (x - x0) / h;
        eta = (y - y0) / h;

        n1 = node_id(i,     j,     n_side);
        n2 = node_id(i + 1, j,     n_side);
        n3 = node_id(i,     j + 1, n_side);
        n4 = node_id(i + 1, j + 1, n_side);

        if eta <= xi
            elem = [n1, n2, n4];
            weights = [1 - xi, xi - eta, eta];
        else
            elem = [n1, n4, n3];
            weights = [1 - eta, xi, eta - xi];
        end

        for r = 1:3
            ptr = ptr + 1;
            rows(ptr) = q;
            cols(ptr) = elem(r);
            vals(ptr) = weights(r);
        end
    end

    B = sparse(rows, cols, vals, num_obs, size(coords, 1));
end

function id = node_id(i, j, n_side)
%NODE_ID
% Return the global node index for one-based grid indices (i,j).

    id = i + (j - 1) * n_side;
end
