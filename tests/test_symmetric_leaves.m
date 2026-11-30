function tests = test_symmetric_leaves
% Symmetric leaves. The symmetric routines replace each recovered leaf by
% its symmetric part. The construction is not affected:
% same factors, same matvecs, same random numbers. The error cannot grow, and
% PEELING_STORAGE counts one triangle per leaf relative to N^2/2.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
    addpath(fullfile(root,'methods'));
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
end

function testAdaptiveLeavesAreTheSymmetricPartOfTheRecoveredLeaves(testCase)
    [A,op] = decaying_kernel(128);
    rng(21,'twister');
    [H,info] = adaptive_peeling(op,1e-2,128,4);
    state = rng;
    rng(21,'twister');
    [H0,info0] = adaptive_peeling(op,1e-2,128,4,struct('symmetrize_leaves',false));
    state0 = rng;
    % The construction does not change.
    testCase.verifyEqual(H.levels,H0.levels);
    testCase.verifyEqual(info.matvecs,info0.matvecs);
    testCase.verifyEqual(state,state0);
    testCase.verifyGreaterThan(H.L_used,1);
    asymmetry = 0;
    for k = 1:numel(H.diagonal_blocks)
        D0 = H0.diagonal_blocks{k};
        testCase.verifyEqual(H.diagonal_blocks{k},(D0+D0')/2);
        testCase.verifyTrue(isequal(H.diagonal_blocks{k},H.diagonal_blocks{k}'));
        asymmetry = asymmetry+norm(D0-D0','fro')^2;
    end
    % The recovered leaves are visibly nonsymmetric in this example, and the
    % symmetric part has the smaller error.
    testCase.verifyGreaterThan(sqrt(asymmetry),1e-6*norm(A,'fro'));
    M = materialize_peeling_approximation(H); M0 = materialize_peeling_approximation(H0);
    testCase.verifyEqual(M,M');
    testCase.verifyLessThan(norm(A-M,'fro'),norm(A-M0,'fro'));
    % The error of the symmetric part is the symmetric part of the error.
    E0 = A-M0;
    testCase.verifyLessThanOrEqual(norm((A-M)-(E0+E0')/2,'fro'),1e-13*norm(A,'fro'));
end

function testFixedRankLeavesAreSymmetrizedInTheSameWay(testCase)
    [A,op] = decaying_kernel(128);
    rng(22,'twister');
    H = fixed_rank_peeling(op,[6 4 4],128);
    rng(22,'twister');
    H0 = fixed_rank_peeling(op,[6 4 4],128,struct('symmetrize_leaves',false));
    testCase.verifyEqual(H.levels,H0.levels);
    for k = 1:numel(H.diagonal_blocks)
        D0 = H0.diagonal_blocks{k};
        testCase.verifyEqual(H.diagonal_blocks{k},(D0+D0')/2);
    end
    M = materialize_peeling_approximation(H); M0 = materialize_peeling_approximation(H0);
    testCase.verifyLessThan(norm(A-M,'fro'),norm(A-M0,'fro'));
end

function testStorageCountsTrianglesRelativeToHalfTheDenseMatrix(testCase)
    [~,op] = decaying_kernel(128);
    N = 128;
    rng(23,'twister');
    H = adaptive_peeling(op,1e-2,N,4);
    r = [H.levels.rank]; s = H.leaf_size; nb = N/s;
    storage = peeling_storage(H);
    testCase.verifyTrue(storage.symmetric_leaves);
    testCase.verifyEqual(storage.factor_entries,N*sum(r));
    testCase.verifyEqual(storage.leaf_entries,nb*s*(s+1)/2);
    testCase.verifyEqual(storage.entries,N*sum(r)+N*(s+1)/2);
    testCase.verifyEqual(storage.dense_entries,N^2/2);
    testCase.verifyEqual(storage.percent,100*(2*sum(r)+s+1)/N,'RelTol',1e-14);
    testCase.verifyEqual(storage.megabytes,8*storage.entries/1e6);
    testCase.verifyEqual(storage.per_row,sum(r)+(s+1)/2);

    % Leaves kept as recovered are counted in full.
    rng(23,'twister');
    H0 = adaptive_peeling(op,1e-2,N,4,struct('symmetrize_leaves',false));
    storage0 = peeling_storage(H0);
    testCase.verifyFalse(storage0.symmetric_leaves);
    testCase.verifyEqual(storage0.entries,N*sum(r)+N*s);

    % Recompression leaves the leaves unchanged, so they stay triangles.
    stream = RandStream('mt19937ar','Seed',24);
    X = randn(stream,N,8); AX = op(X);
    F = recompress_peeling(H,X,AX,1e-2);
    rf = [F.levels.rank];
    testCase.verifyEqual(F.diagonal_blocks,H.diagonal_blocks);
    testCase.verifyEqual(peeling_storage(F).entries,N*sum(rf)+N*(s+1)/2);
end

function testStorageOfTheGeneralFormat(testCase)
    N = 64;
    x = linspace(0,1,N)';
    A = 1./(1+30*abs(x-x'))+diag(2+x)+0.2*triu(1./(1+30*abs(x-x')));
    rng(25,'twister');
    H = adaptive_peeling_general(@(X)A*X,@(X)A'*X,1e-3,N,4);
    r = [H.levels.rank]; s = H.leaf_size;
    storage = peeling_storage(H);
    testCase.verifyFalse(storage.symmetric_leaves);
    testCase.verifyEqual(storage.entries,2*N*sum(r)+N*s);
    testCase.verifyEqual(storage.dense_entries,N^2);
    testCase.verifyEqual(storage.percent,100*(2*sum(r)+s)/N,'RelTol',1e-14);
end

function testOptionMustBeLogical(testCase)
    [~,op] = decaying_kernel(64);
    testCase.verifyError(@()adaptive_peeling(op,1e-2,64,4,struct('symmetrize_leaves',1)), ...
        'MATLAB:invalidType');
    testCase.verifyError(@()fixed_rank_peeling(op,[4 4],64,struct('symmetrize_leaves',1)), ...
        'MATLAB:invalidType');
    testCase.verifyError(@()peeling_storage(eye(4)),'peeling_storage:representation');
end

function [A,op] = decaying_kernel(N)
% Symmetric matrix whose off-diagonal blocks have decaying singular values,
% so a loose tolerance leaves visible errors in the recovered leaves.
    x = linspace(0,1,N)';
    A = 1./(1+25*abs(x-x'))+diag(2+x);
    op = @(X)A*X;
end
