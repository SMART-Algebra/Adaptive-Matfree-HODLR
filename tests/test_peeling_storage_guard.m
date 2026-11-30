function tests = test_peeling_storage_guard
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

function testLargeOddDimensionFailsBeforeOperatorOrRandomness(testCase)
    before = rng;
    testCase.verifyError(@()adaptive_peeling(@unexpected_apply,1e-6,2049,4), ...
        'adaptive_peeling:leafSizeLimit');
    testCase.verifyEqual(rng,before);
end

function testOversizedInitialBlockIsAlsoGuarded(testCase)
    before = rng;
    testCase.verifyError(@()adaptive_peeling(@unexpected_apply,1e-6,2048,2048), ...
        'adaptive_peeling:leafSizeLimit');
    testCase.verifyEqual(rng,before);
end

function testSmallOddFallbackWarnsAndRemainsExact(testCase)
    H = [];
    N = 17;
    d = (1:N)';
    testCase.verifyWarning(@build,'adaptive_peeling:uncompressedLeaf');
    testCase.verifyEmpty(H.levels);
    testCase.verifyEqual(H.leaf_size,N);
    testCase.verifyEqual(H.diagonal_blocks{1},diag(d));

    function build()
        H = adaptive_peeling(@(X)d.*X,1e-6,N,4);
    end
end

function testRankBasedFallbackHonorsLimitAndOverride(testCase)
    A = flipud(eye(16));
    rng(1,'twister');
    testCase.verifyError(@()adaptive_peeling(@(X)A*X,1e-14,16,4, ...
        struct('max_leaf_size',8)),'adaptive_peeling:leafSizeLimit');
    H = [];
    rng(1,'twister');
    testCase.verifyWarning(@build,'adaptive_peeling:uncompressedLeaf');
    testCase.verifyEqual(H.diagonal_blocks{1},A);

    function build()
        H = adaptive_peeling(@(X)A*X,1e-14,16,4,struct('max_leaf_size',16));
    end
end

function testPartialHierarchyAlsoHonorsLeafLimit(testCase)
    N = 64;
    u = (1:N)'/N;
    op = @(X)2*X+u*(u'*X);
    rng(1,'twister');
    testCase.verifyError(@()adaptive_peeling(op,1e-10,N,4, ...
        struct('max_leaf_size',4)),'adaptive_peeling:leafSizeLimit');
    rng(1,'twister');
    H = adaptive_peeling(op,1e-10,N,4,struct('max_leaf_size',8));
    testCase.verifyEqual(H.leaf_size,8);
    X = ones(N,2);
    testCase.verifyLessThan(norm(apply_peeling_approximation(H,X)-op(X),'fro'),1e-10);
end

function testGeneralRoutineHonorsLeafLimit(testCase)
    N = 64;
    u = (1:N)'/N; v = cos(1:N)';
    A = 2*eye(N)+u*v';
    rng(1,'twister');
    testCase.verifyError(@()adaptive_peeling_general(@(X)A*X,@(X)A'*X,1e-10,N,4, ...
        struct('max_leaf_size',8)),'adaptive_peeling_general:leafSize');
    rng(1,'twister');
    H = adaptive_peeling_general(@(X)A*X,@(X)A'*X,1e-10,N,4,struct('max_leaf_size',16));
    testCase.verifyEqual(H.leaf_size,16);
end

function Y = unexpected_apply(~)
    error('test_peeling_storage_guard:unexpectedApply', ...
        'The size guard must run before the operator is applied.');
    Y = []; %#ok<UNRCH>
end
