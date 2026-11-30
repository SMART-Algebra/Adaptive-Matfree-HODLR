function tests = test_fixed_rank_peeling
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
    addpath(fullfile(root,'methods'));
    addpath(genpath(fullfile(root,'problems')));
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
end

function S = dense_schur(A, I1, I2, I3)
    A11 = full(A(I1,I1)); A22 = full(A(I2,I2));
    S = full(A(I3,I3)) - full(A(I3,I1))*(A11\full(A(I1,I3))) - full(A(I3,I2))*(A22\full(A(I2,I3)));
end

function testPrescribedRanksMatchDenseReference(testCase)
    rng(5);
    [A, I1, I2, I3] = poisson_2d_matrix(7, 256);
    S = dense_schur(A, I1, I2, I3);
    mv = @(X) S*X;
    H = fixed_rank_peeling(mv, [16 16 16], 256);
    testCase.verifyEqual(H.L_used, 3);
    testCase.verifyEqual(H.leaf_size, 32);
    err = norm(S - apply_peeling_approximation(H, eye(256)),'fro')/norm(S,'fro');
    testCase.verifyLessThan(err, 1e-6);
    H_low = fixed_rank_peeling(mv, [2 2 2], 256);
    err_low = norm(S - apply_peeling_approximation(H_low, eye(256)),'fro')/norm(S,'fro');
    testCase.verifyGreaterThan(err_low, err);
end

function testCountedColumnsEqualCostModel(testCase)
    rng(6);
    [A, I1, I2, I3] = poisson_2d_matrix(7, 256);
    S = dense_schur(A, I1, I2, I3);
    columns = 0;
    function Y = counted(X), columns = columns + size(X,2); Y = S*X; end
    ranks = [12 9 5];
    fixed_rank_peeling(@counted, ranks, 256);
    testCase.verifyEqual(columns, 2*sum(ranks) + 256/2^numel(ranks));
end

function testInvalidDepthErrors(testCase)
    mv = @(X) X;
    testCase.verifyError(@() fixed_rank_peeling(mv, [4 4 4 4 4 4 4 4 4], 256), 'fixed_rank_peeling:depth');
    testCase.verifyError(@() fixed_rank_peeling(mv, [200], 256), 'fixed_rank_peeling:rank');
end
