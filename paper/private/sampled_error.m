function value = sampled_error(AX, HX)
%SAMPLED_ERROR Error estimate ||AX - HX||_F / ||AX||_F on given sample products.
    denominator = norm(AX,'fro');
    residual = norm(AX-HX,'fro');
    if denominator == 0 && residual == 0, value = 0; else, value = residual/denominator; end
end
