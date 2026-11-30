function tests = test_peeling_options
% Random streams, the level observer, and the information returned by
% adaptive_peeling.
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

function testSeparateStreamsLeaveTheGlobalStreamUntouched(testCase)
    [A,op] = kernel_matrix(128);
    opts = stream_options(101,303);
    before = rng;
    [H,info] = adaptive_peeling(op,1e-6,128,4,opts);
    testCase.verifyEqual(rng,before);
    testCase.verifyGreaterThan(H.L_used,1);
    testCase.verifyEqual(info.accepted_depth,H.L_used);
    testCase.verifyEqual(info.matvecs.recovery,H.leaf_size);
    verify_relative(testCase,materialize_peeling_approximation(H),A,1e-5);

    % The same seeds give the same approximation.
    H2 = adaptive_peeling(op,1e-6,128,4,stream_options(101,303));
    testCase.verifyEqual(H2,H);

    % A new recovery stream changes the leaves only; with a loose tolerance
    % the recovered leaves depend on the signs.
    Ha = adaptive_peeling(op,1e-2,128,4,stream_options(101,303));
    Hb = adaptive_peeling(op,1e-2,128,4,stream_options(101,304));
    testCase.verifyEqual(Hb.levels,Ha.levels);
    testCase.verifyNotEqual(Hb.diagonal_blocks,Ha.diagonal_blocks);
end

function testGlobalStreamIsUsedByDefault(testCase)
    [~,op] = kernel_matrix(128);
    rng(5,'twister');
    H = adaptive_peeling(op,1e-6,128,4);
    after = rng;
    rng(5,'twister');
    H2 = adaptive_peeling(op,1e-6,128,4);
    testCase.verifyEqual(H2,H);
    testCase.verifyEqual(rng,after);
    rng(5,'twister');
    testCase.verifyNotEqual(rng,after);
end

function testObserverSeesEveryLevelAndDoesNotChangeTheResult(testCase)
    [~,op] = kernel_matrix(128);
    seen = [];
    rng(7,'twister');
    [H,info] = adaptive_peeling(op,1e-6,128,4,struct('level_observer',@observe));
    rng(7,'twister');
    [H0,info0] = adaptive_peeling(op,1e-6,128,4);
    testCase.verifyEqual(H,H0);
    testCase.verifyEqual(info.matvecs,info0.matvecs);
    testCase.verifyEqual(seen,[info.levels.level]);
    testCase.verifyEqual(arrayfun(@(v)v.observation.columns,info.levels),[info.levels.rank]);
    accepted = [info.levels.accepted];
    testCase.verifyEqual([info.levels(accepted).rank],[H.levels.rank]);
    testCase.verifyEqual([info.levels(accepted).error_estimate],[H.levels.err]);
    testCase.verifyTrue(all([info.levels(accepted).error_estimate] <= 1e-6));
    testCase.verifyEmpty([info0.levels.observation]);

    function observation = observe(factors,record)
        seen(end+1) = record.level;
        observation = struct('columns',size(factors.fullQ,2));
    end
end

function testMatvecCountFollowsTheCostFormula(testCase)
    % Without a discarded level the construction uses
    % 2*sum(ranks) + L*blocksize + leaf_size matvecs.
    [~,op] = kernel_matrix(256);
    b = 4;
    rng(9,'twister');
    [H,info] = adaptive_peeling(op,1e-8,256,b,struct('max_levels',3));
    testCase.verifyEqual(H.L_used,3);
    r = [H.levels.rank];
    testCase.verifyEqual(info.matvecs.construction,2*sum(r)+H.L_used*b);
    testCase.verifyEqual(info.matvecs.recovery,H.leaf_size);
    testCase.verifyEqual(info.matvecs.total,2*sum(r)+H.L_used*b+H.leaf_size);
end

function testInvalidOptions(testCase)
    [~,op] = kernel_matrix(64);
    testCase.verifyError(@()adaptive_peeling(op,0.1,64,4,struct('construction_stream',1)), ...
        'adaptive_peeling:stream');
    testCase.verifyError(@()adaptive_peeling(op,0.1,64,4,struct('level_observer',1)), ...
        'adaptive_peeling:observer');
    testCase.verifyError(@()adaptive_peeling(op,0.1,64,4,struct('blocksize',8)), ...
        'adaptive_peeling:unknownOption');
end

function opts = stream_options(construction_seed,recovery_seed)
    opts = struct('construction_stream',RandStream('mt19937ar','Seed',construction_seed), ...
        'recovery_stream',RandStream('mt19937ar','Seed',recovery_seed));
end

function [A,op] = kernel_matrix(N)
% Symmetric matrix whose off-diagonal blocks have decaying singular values.
    x = linspace(0,1,N)';
    A = 1./(1+25*abs(x-x'))+diag(2+x);
    op = @(X)A*X;
end

function verify_relative(testCase,actual,expected,tolerance)
    testCase.verifyLessThanOrEqual(norm(actual-expected,'fro'), ...
        tolerance*norm(expected,'fro'));
end
