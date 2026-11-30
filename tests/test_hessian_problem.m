function tests = test_hessian_problem
% The matrix-free data-misfit Hessian against explicitly formed matrices.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    project_root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
    addpath(genpath(fullfile(project_root, 'problems')));
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
end

function testCholeskyFactorWhitensMass(testCase)
    p = natural_problem();
    L = p.mass_cholesky;
    testCase.verifyTrue(issparse(L));
    testCase.verifyTrue(istril(L));
    verify_relative(testCase, full(L*L'), full(p.M), 2e-14);
    C = full(L') \ eye(p.size);                 % C'*M*C = I
    verify_relative(testCase, C'*p.M*C, eye(p.size), 2e-14);
end

function testMatvecMatchesExplicitFormula(testCase)
    p = natural_problem();
    C = full(p.mass_cholesky') \ eye(p.size);
    F = p.B * (p.S \ p.M_rhs);                  % source-to-observation map
    H_expected = C' * (full(F'*F)/(p.sigma^2)) * C;
    H = p.matvec(eye(p.size));
    verify_relative(testCase, H, H_expected, 2e-13);
    verify_relative(testCase, H, H', 2e-13);
    lambda = eig((H+H')/2);
    testCase.verifyGreaterThanOrEqual(min(lambda), -2e-13*norm(H, 2));
    verify_relative(testCase, p.matvec_transpose(eye(p.size)), H', 2e-13);
end

function testNoiseLevelAndTrueState(testCase)
    p = natural_problem();
    verify_relative(testCase, p.u_true, p.S \ (p.M_rhs*p.m_true), 1e-12);
    verify_relative(testCase, p.y_true, p.B*p.u_true, 1e-14);
    testCase.verifyEqual(p.sigma, p.noise_level*norm(p.y_true)/sqrt(numel(p.y_true)), 'RelTol', 1e-14);
end

function testKdTreePermutationAndBlockApplication(testCase)
    stream = RandStream('mt19937ar', 'Seed', 19);
    natural = natural_problem();
    opts = small_options();
    opts.use_kdtree = true;
    kd = create_problem('Hessian', opts);
    H_natural = natural.matvec(eye(natural.size));
    q = kd.permutation;
    testCase.verifyEqual(sort(q), (1:kd.size)');
    X = randn(stream, kd.size, 3);
    Y = kd.matvec(X);
    verify_relative(testCase, Y, H_natural(q, q)*X, 2e-13);
    for j = 1:3
        verify_relative(testCase, Y(:, j), kd.matvec(X(:, j)), 2e-13);
    end
end

function testDefaultsAreThoseOfThePaper(testCase)
    p = create_problem('Hessian', struct('num_elements', 7));
    testCase.verifyEqual(p.size, 64);
    testCase.verifyEqual(p.num_obs_side, 8);
    testCase.verifyEqual([p.kappa, p.reaction, p.noise_level], [1e-2, 0.5, 1e-2]);
    testCase.verifyTrue(p.use_kdtree);
    testCase.verifyEqual(p.leaf_size, 16);
end

function testSetupDoesNotChangeRandomStream(testCase)
    rng(29, 'twister');
    before = rng;
    natural_problem();
    testCase.verifyEqual(rng, before);
end

function opts = small_options()
    opts = struct('num_elements', 7, 'num_obs_side', 8, ...
        'use_kdtree', false, 'leaf_size', 8);
end

function p = natural_problem()
    p = create_problem('Hessian', small_options());
end

function verify_relative(testCase, actual, expected, tolerance)
    testCase.verifyLessThanOrEqual(norm(actual-expected, 'fro'), ...
        tolerance*max(1, norm(expected, 'fro')));
end
