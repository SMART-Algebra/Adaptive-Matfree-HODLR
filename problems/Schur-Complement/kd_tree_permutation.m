function perm = kd_tree_permutation(coords, leaf_size)
%KD_TREE_PERMUTATION
% Compute a recursive kd-tree ordering for geometric separator coordinates.
%
% Input:
%   coords    : N-by-d coordinate array
%   leaf_size : recursion stops when a block has at most leaf_size points
%
% Output:
%   perm      : permutation vector defining the kd-tree ordering

    ids = (1:size(coords, 1)).';
    perm = kd_tree_recurse(ids, coords, leaf_size);
end

function order = kd_tree_recurse(ids, coords, leaf_size)
% Recursively split the active point set along its longest coordinate span.

    if numel(ids) <= leaf_size
        [~, local_order] = sortrows(coords(ids, :));
        order = ids(local_order);
        return;
    end

    points = coords(ids, :);
    spans = max(points, [], 1) - min(points, [], 1);
    [~, split_dim] = max(spans);

    [~, local_order] = sortrows(points, split_dim);
    ids = ids(local_order);

    mid = floor(numel(ids) / 2);
    left_ids = ids(1:mid);
    right_ids = ids(mid+1:end);

    order = [kd_tree_recurse(left_ids, coords, leaf_size); ...
             kd_tree_recurse(right_ids, coords, leaf_size)];
end
