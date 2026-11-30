function Y = apply_peeling_level_general(level, X, mode)
%APPLY_PEELING_LEVEL_GENERAL Apply one level of a general (nonsymmetric)
% peeling approximation, or its transpose, without forming the blocks.
%   Y = apply_peeling_level_general(level, X)              applies the level
%   Y = apply_peeling_level_general(level, X, 'transpose') applies its transpose
% Factors of a sibling pair with index sets I (left) and J (right):
%   block (I,J) = fullQ_LR(I,:) * fullHTQ_LR(J,:)'
%   block (J,I) = fullQ_RL(J,:) * fullHTQ_RL(I,:)'
    if nargin < 3, mode = 'normal'; end
    transpose_mode = strncmpi(mode,'t',1);
    N = size(X,1);
    Y = full(zeros(N,size(X,2),'like',X));
    s = level.size(1);
    for block = 1:2:level.nb
        left  = (block-1)*s+(1:s);
        right = block*s+(1:s);
        QL = level.fullQ_LR(left,:);   BL = level.fullHTQ_LR(right,:);
        QR = level.fullQ_RL(right,:);  BR = level.fullHTQ_RL(left,:);
        if ~transpose_mode
            Y(left,:)  = QL*(BL'*X(right,:));
            Y(right,:) = QR*(BR'*X(left,:));
        else
            Y(right,:) = BL*(QL'*X(left,:));
            Y(left,:)  = BR*(QR'*X(right,:));
        end
    end
end
