function tests = test_randqb_termination
% Regression checks for stopping before QR extension and clipped rank growth.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    project_root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
    addpath(fullfile(project_root, 'methods'));
    testCase.TestData.methods = {@adaptive_randqb};
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
end

function testFullBasisStopsWithoutExtension(testCase)
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, eye(16), 16, 4);
        verify_factors(testCase, eye(16), ATQ, Q, cost, 16, true);
        testCase.verifyEqual(widths_A, [4, 4, 4, 4, 4]);
        testCase.verifyEqual(widths_AT, [4, 4, 4, 4]);
    end
end

function testInitialBlockClippedToRowDimension(testCase)
    A = [eye(5), zeros(5, 6)];
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, A, 11, 12);
        verify_factors(testCase, A, ATQ, Q, cost, 5, true);
        testCase.verifyEqual(widths_A, [11, 12]);
        testCase.verifyEqual(widths_AT, 5);
    end
end

function testFinalBlockClippedToDimension(testCase)
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, eye(10), 20, 4);
        verify_factors(testCase, eye(10), ATQ, Q, cost, 10, true);
        testCase.verifyEqual(widths_A, [4, 4, 4, 4]);
        testCase.verifyEqual(widths_AT, [4, 4, 2]);
    end
end

function testFinalBlockClippedToUserCap(testCase)
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, eye(12), 10, 4);
        verify_factors(testCase, eye(12), ATQ, Q, cost, 10, false);
        testCase.verifyEqual(widths_A, [4, 4, 4, 4]);
        testCase.verifyEqual(widths_AT, [4, 4, 2]);
        testCase.verifyGreaterThan(norm(eye(12)-Q*ATQ', 'fro') / sqrt(12), 0.1);
    end
end

function testInitialBlockClippedToUserCap(testCase)
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, eye(12), 3, 8);
        verify_factors(testCase, eye(12), ATQ, Q, cost, 3, false);
        testCase.verifyEqual(widths_A, [3, 8]);
        testCase.verifyEqual(widths_AT, 3);
    end
end

function testTallMatrixStopsAtColumnDimension(testCase)
    problem_stream = RandStream('mt19937ar', 'Seed', 9);
    A = randn(problem_stream, 11, 5);
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, A, 20, 3);
        verify_factors(testCase, A, ATQ, Q, cost, 5, true);
        testCase.verifyEqual(widths_A, [3, 3, 3]);
        testCase.verifyEqual(widths_AT, [3, 2]);
    end
end

function testSuccessfulTestDoesNotApplyTransposeAgain(testCase)
    A = diag([4, 1, zeros(1, 14)]);
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, A, 16, 4);
        verify_factors(testCase, A, ATQ, Q, cost, 4, true);
        testCase.verifyEqual(widths_A, [4, 4]);
        testCase.verifyEqual(widths_AT, 4);
    end
end

function testZeroOperator(testCase)
    A = zeros(7, 5);
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, A, 5, 4);
        verify_factors(testCase, A, ATQ, Q, cost, 4, true);
        testCase.verifyEqual(widths_A, [4, 4]);
        testCase.verifyEqual(widths_AT, 4);
    end
end

function testZeroRankCap(testCase)
    A = eye(7);
    for method = testCase.TestData.methods
        [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method{1}, A, 0, 4);
        verify_factors(testCase, A, ATQ, Q, cost, 0, false);
        testCase.verifyEqual(widths_A, 0);
        testCase.verifyEmpty(widths_AT);
    end
end

function verify_factors(testCase, A, ATQ, Q, cost, expected_rank, exact)
    testCase.verifySize(Q, [size(A, 1), expected_rank]);
    testCase.verifySize(ATQ, [size(A, 2), expected_rank]);
    testCase.verifyEqual(cost, 2*expected_rank);
    testCase.verifyLessThanOrEqual(norm(Q'*Q-eye(expected_rank), 'fro'), 1e-12);
    testCase.verifyLessThanOrEqual(norm(ATQ-A'*Q, 'fro'), 1e-12);
    if exact
        testCase.verifyLessThanOrEqual(norm(A-Q*ATQ', 'fro'), 1e-12*max(1, norm(A, 'fro')));
    end
end

function [ATQ, Q, cost, widths_A, widths_AT] = run_counted(method, A, max_rank, block_size)
    rng(1, 'twister');
    widths_A = [];
    widths_AT = [];
    [ATQ, Q, cost] = method(@apply_A, @apply_AT, size(A, 2), 1e-12, max_rank, block_size);

    function Y = apply_A(X)
        widths_A(end+1) = size(X, 2);
        Y = A*X;
    end

    function Y = apply_AT(X)
        widths_AT(end+1) = size(X, 2);
        Y = A'*X;
    end
end
