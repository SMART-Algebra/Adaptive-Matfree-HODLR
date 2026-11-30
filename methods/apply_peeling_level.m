function Y = apply_peeling_level(level, X)
%APPLY_PEELING_LEVEL Apply the sibling blocks of one level of a symmetric
% peeling approximation without forming them. For the pair with index sets
% I (left) and J (right), the block (I,J) is fullQ(I,:)*fullHQ(J,:)' and the
% block (J,I) is its transpose.
    N = size(X,1);
    Y = full(zeros(N,size(X,2),'like',X));
    s = level.size(1);
    for block = 1:2:level.nb
        left = (block-1)*s+(1:s);
        right = block*s+(1:s);
        Q = level.fullQ(left,:);
        B_transpose = level.fullHQ(right,:);
        Y(left,:) = Q*(B_transpose'*X(right,:));
        Y(right,:) = B_transpose*(Q'*X(left,:));
    end
end
