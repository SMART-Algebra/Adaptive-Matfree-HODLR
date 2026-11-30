function tests = test_peeling_termination
% Termination of the adaptive construction. By default a level ends the
% construction when its rank reaches the cutoff (half the sibling-block size
% in the symmetric routine). With opts.rank_cutoff = false the levels are
% attempted up to the intended depth, a basis may grow up to the
% sibling-block size, and a level is discarded only when its test fails
% although no further increment fits. The paper uses the lifted cutoff for
% the Hessian block-size comparison at a common intended depth.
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

function testLiftedCutoffAttemptsEveryLevelThatHoldsOneIncrement(testCase)
    % N = 64 and block size 4: the sibling blocks of levels 1 to 4 have 32,
    % 16, 8, and 4 rows, so four levels are attempted and the leaves have
    % size 4. The off-diagonal blocks have rank one, so every level passes.
    [A,op] = rank_one_update(64);
    rng(11,'twister');
    [H,info] = adaptive_peeling(op,1e-10,64,4,struct('rank_cutoff',false));
    testCase.verifyEqual(H.L_used,4);
    testCase.verifyEqual(H.leaf_size,4);
    testCase.verifyEqual([info.levels.rank],[4 4 4 4]);
    testCase.verifyTrue(all([info.levels.accepted]));
    verify_relative(testCase,materialize_peeling_approximation(H),A,1e-9);
    % 2*4+4 matvecs per level and 4 for the leaves, as in the cost model.
    testCase.verifyEqual(info.matvecs.total,4*12+4);
end

function testDefaultCutoffKeepsLeavesOfTwiceTheBlockSize(testCase)
    % Same matrix with the default rank cutoff. One increment of 4 columns
    % is half of a sibling block of level 3 (8 rows), so level 3 is the last
    % level and the leaves have size 8.
    [A,op] = rank_one_update(64);
    rng(11,'twister');
    [H,info] = adaptive_peeling(op,1e-10,64,4);
    testCase.verifyEqual(H.L_used,3);
    testCase.verifyEqual(H.leaf_size,8);
    testCase.verifyTrue(all([info.levels.accepted]));
    verify_relative(testCase,materialize_peeling_approximation(H),A,1e-9);
    testCase.verifyEqual(info.matvecs.total,3*12+8);
end

function testIntendedDepthLimitsTheLevels(testCase)
    [A,op] = rank_one_update(64);
    rng(11,'twister');
    [H,info] = adaptive_peeling(op,1e-10,64,4,struct('max_levels',2,'rank_cutoff',false));
    testCase.verifyEqual(H.L_used,2);
    testCase.verifyEqual(H.leaf_size,16);
    testCase.verifyEqual(info.intended_depth,2);
    testCase.verifyEqual(info.accepted_depth,2);
    verify_relative(testCase,materialize_peeling_approximation(H),A,1e-9);
    testCase.verifyEqual(info.matvecs.total,2*12+16);
end

function testRankAboveHalfTheBlockDoesNotEndConstruction(testCase)
    % The level-1 sibling blocks have rank 21, above half their size of 32.
    % With the cutoff lifted, the construction accepts the level with 24
    % columns and goes on to the finer levels, whose sibling blocks have
    % rank one. With the default cutoff, level 1 is discarded at 16 columns
    % and the result is one dense leaf.
    N = 64;
    stream = RandStream('mt19937ar','Seed',5);
    [U,~] = qr(randn(stream,N/2,20),0);
    [V,~] = qr(randn(stream,N/2,20),0);
    B = U*diag(linspace(1,0.1,20))*V';
    u = (1:N)'/N;
    A = diag(linspace(2,3,N))+u*u'+[zeros(N/2),B;B',zeros(N/2)];
    rng(12,'twister');
    [H,info] = adaptive_peeling(@(X)A*X,1e-8,N,4,struct('rank_cutoff',false));
    testCase.verifyEqual(info.levels(1).rank,24);
    testCase.verifyGreaterThan(info.levels(1).rank,N/4);
    testCase.verifyTrue(info.levels(1).accepted);
    testCase.verifyEqual(H.L_used,4);
    testCase.verifyEqual([info.levels(2:4).rank],[4 4 4]);
    verify_relative(testCase,materialize_peeling_approximation(H),A,1e-7);

    rng(12,'twister');
    [H0,info0] = testCase.verifyWarning(@()adaptive_peeling(@(X)A*X,1e-8,N,4), ...
        'adaptive_peeling:uncompressedLeaf');
    testCase.verifyEqual(numel(info0.levels),1);
    testCase.verifyFalse(info0.levels(1).accepted);
    testCase.verifyEqual(info0.levels(1).rank,16);
    testCase.verifyEqual(info0.levels(1).stop_reason,'rank_half_reached_but_tolerance_not_met');
    testCase.verifyEqual(H0.L_used,0);
    testCase.verifyEqual(H0.leaf_size,N);
end

function testLevelRejectedAtFullBlockEndsConstruction(testCase)
    % Level 1 is accepted at the loose tolerance 0.1 and leaves an error of
    % that relative size. The level-2 sibling blocks are much smaller than
    % this inherited error, so the level-2 test fails for every rank. The
    % basis grows to the full block size 16, the level is discarded, and the
    % construction returns the first level with leaves of size 32.
    N = 64; tol = 0.1;
    stream = RandStream('mt19937ar','Seed',6);
    [U,~] = qr(randn(stream,N/2),0);
    [V,~] = qr(randn(stream,N/2),0);
    B = U*diag(0.8.^(0:N/2-1))*V';
    E = 1e-6*randn(stream,N); E = (E+E')/2;
    A = diag(linspace(2,3,N))+E;
    A(1:N/2,N/2+1:N) = B; A(N/2+1:N,1:N/2) = B';
    rng(13,'twister');
    [H,info] = adaptive_peeling(@(X)A*X,tol,N,4,struct('rank_cutoff',false));
    testCase.verifyEqual(numel(info.levels),2);
    testCase.verifyTrue(info.levels(1).accepted);
    testCase.verifyFalse(info.levels(2).accepted);
    testCase.verifyEqual(info.levels(2).rank,16);
    testCase.verifyEqual(info.levels(2).stop_reason,'next_increment_exceeds_block_size');
    testCase.verifyEqual(H.L_used,1);
    testCase.verifyEqual(H.leaf_size,32);
    % The rejected level costs 2*16+4 matvecs and the leaves 32.
    r1 = info.levels(1).rank;
    testCase.verifyEqual(info.matvecs.construction,(2*r1+4)+(2*16+4));
    testCase.verifyEqual(info.matvecs.recovery,32);
    verify_relative(testCase,materialize_peeling_approximation(H),A,3*tol);
end

function testGeneralRoutineFollowsTheSameRule(testCase)
    N = 64;
    u = (1:N)'/N; v = cos(1:N)';
    A = diag(linspace(2,3,N))+u*v';
    mv = @(X)A*X; mvt = @(X)A'*X;
    rng(14,'twister');
    H = adaptive_peeling_general(mv,mvt,1e-10,N,4,struct('rank_cutoff',false));
    testCase.verifyEqual(H.L_used,4);
    testCase.verifyEqual(H.leaf_size,4);
    verify_relative(testCase,materialize_peeling_approximation_general(H),A,1e-9);
    rng(14,'twister');
    H2 = adaptive_peeling_general(mv,mvt,1e-10,N,4,struct('max_levels',1,'rank_cutoff',false));
    testCase.verifyEqual(H2.L_used,1);
    testCase.verifyEqual(H2.leaf_size,32);
    verify_relative(testCase,materialize_peeling_approximation_general(H2),A,1e-9);
    % Default: the quarter-block cutoff ends the construction at level 2,
    % where one increment of 4 columns is a quarter of the 16 rows.
    rng(14,'twister');
    H0 = adaptive_peeling_general(mv,mvt,1e-10,N,4);
    testCase.verifyEqual(H0.L_used,2);
    testCase.verifyEqual(H0.leaf_size,16);
    % The intended depth also applies with the cutoff.
    rng(14,'twister');
    H1 = adaptive_peeling_general(mv,mvt,1e-10,N,4,struct('max_levels',1));
    testCase.verifyEqual(H1.L_used,1);
    testCase.verifyError(@()adaptive_peeling_general(mv,mvt,1e-10,N,4, ...
        struct('rank_cutoff',false,'cutoff_fraction',0.5)),'adaptive_peeling_general:cutoffConflict');
end

function testRankCutoffOptionMustBeLogical(testCase)
    [~,op] = rank_one_update(64);
    testCase.verifyError(@()adaptive_peeling(op,1e-10,64,4,struct('rank_cutoff',1)), ...
        'MATLAB:invalidType');
    testCase.verifyError(@()adaptive_peeling_general(op,op,1e-10,64,4,struct('rank_cutoff',1)), ...
        'MATLAB:invalidType');
end

function [A,op] = rank_one_update(N)
    u = (1:N)'/N;
    A = diag(linspace(2,3,N))+u*u';
    op = @(X)A*X;
end

function verify_relative(testCase,actual,expected,tolerance)
    testCase.verifyLessThanOrEqual(norm(actual-expected,'fro'), ...
        tolerance*norm(expected,'fro'));
end
