function perm = hessian_kd_tree_permutation(coords, leaf_size)
%HESSIAN_KD_TREE_PERMUTATION
% Construct the kd-tree ordering used for the Hessian problem.
%
%   if n <= leaf_size:
%       keep the current order
%   else:
%       split along the first coordinate direction with maximum span
%       sort only by that coordinate
%       recurse on the two halves
%
% Input:
%   coords    : N-by-2 array of degree-of-freedom coordinates
%   leaf_size : recursion stops once a block has at most leaf_size indices
%
% Output:
%   perm      : permutation vector such that H_kd = H(perm, perm)

    if nargin < 2 || isempty(leaf_size)
        leaf_size = 16;
    end

    N = size(coords, 1);
    indices = (1:N).';

    perm = recurse_kd_tree(indices, coords, leaf_size);
end

function perm = recurse_kd_tree(indices, coords, leaf_size)
%RECURSE_KD_TREE
% Recursive helper.

    n = numel(indices);

    if n <= leaf_size
        perm = indices;
        return;
    end

    pts = coords(indices, :);

    span = max(pts, [], 1) - min(pts, [], 1);

    [~, split_dim] = max(span);

    [~, local_order] = sort(pts(:, split_dim), 'ascend');
    sorted_indices = indices(local_order);

    mid = floor(n / 2);

    left_indices = sorted_indices(1:mid);
    right_indices = sorted_indices(mid+1:end);

    perm = [
        recurse_kd_tree(left_indices, coords, leaf_size);
        recurse_kd_tree(right_indices, coords, leaf_size)
    ];
end