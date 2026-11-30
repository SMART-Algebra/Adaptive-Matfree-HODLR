function observer = local_error_observer(A)
%LOCAL_ERROR_OBSERVER Level observer with exact local errors from the dense matrix.
%   observer = LOCAL_ERROR_OBSERVER(A) returns a handle for the option
%   level_observer of ADAPTIVE_PEELING. Create a new observer for every
%   construction. At every level decision it returns a struct with
%     TargetNorm          Frobenius norm of the sibling blocks of the level
%     ContaminationNorm   norm c of the errors of the accepted coarser levels
%                         in the positions that the sample of this level reads
%     ContaminationFloor  c/(target^2+c^2)^(1/2): the smallest value that
%                         the error estimate of this level can approach
%     SiblingError        norm e of the error of the factors under test
%     ExactLocalError     ((e^2+c^2)/(target^2+c^2))^(1/2), the quantity
%                         that the test estimates
%   A is the dense symmetric matrix in the ordering of the construction.
    N = size(A,1);
    coarse_error = zeros(N);        % errors of the accepted levels, in their sibling blocks
    observer = @observe;

    function observation = observe(factors,record)
        s = factors.size(1); nb = factors.nb;
        odd = false(N,1);
        for k = 1:2:nb, odd((k-1)*s+(1:s)) = true; end
        c2 = 2*norm(coarse_error(odd,~odd),'fro')^2;
        a2 = 0; e2 = 0;
        for k = 1:2:nb
            left = (k-1)*s+(1:s); right = k*s+(1:s);
            block = A(left,right);
            err = block - factors.fullQ(left,:)*factors.fullHQ(right,:)';
            a2 = a2 + 2*norm(block,'fro')^2; e2 = e2 + 2*norm(err,'fro')^2;
            if record.accepted
                coarse_error(left,right) = err; coarse_error(right,left) = err';
            end
        end
        D2 = a2 + c2;
        observation = struct('TargetNorm',sqrt(a2),'ContaminationNorm',sqrt(c2), ...
            'ContaminationFloor',sqrt(c2/D2),'SiblingError',sqrt(e2), ...
            'ExactLocalError',sqrt((e2+c2)/D2));
    end
end
