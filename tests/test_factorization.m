function tests = test_factorization
% Factorization and solve. FACTORIZE_PEELING_APPROXIMATION and
% SOLVE_PEELING_APPROXIMATION solve systems with the approximation H, in the
% symmetric and in the general format, to the accuracy of a dense solve
% with the materialized H.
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

function testSymmetricSolveAgreesWithDenseSolve(testCase)
    N = 256;
    A = symmetric_matrix(N);
    rng(3,'twister');
    H = adaptive_peeling(@(X)A*X,1e-6,N,8);
    testCase.assertGreaterThan(H.L_used,2);
    F = factorize_peeling_approximation(H);
    M = materialize_peeling_approximation(H);
    B = randn(N,5);
    X = solve_peeling_approximation(F,B);
    testCase.verifyLessThan(norm(M*X-B,'fro')/norm(B,'fro'),1e-12);
    testCase.verifyLessThan(norm(X-M\B,'fro')/norm(X,'fro'),1e-11);
    % The solution of the original system is accurate to about the
    % tolerance times the condition number.
    testCase.verifyLessThan(norm(A*X-B,'fro')/norm(B,'fro'),1e-4);
    testCase.verifyEqual(F.format,'peeling_hodlr_factorization');
    testCase.verifyEqual(F.N,N);
    testCase.verifyEqual(F.source_format,'peeling_hodlr');
    testCase.verifyGreaterThan(F.rcond_min,1e-4);
end

function testGeneralSolveAgreesWithDenseSolve(testCase)
    N = 256;
    A = nonsymmetric_matrix(N);
    rng(4,'twister');
    H = adaptive_peeling_general(@(X)A*X,@(X)A'*X,1e-6,N,8);
    testCase.assertGreaterThan(H.L_used,2);
    F = factorize_peeling_approximation(H);
    M = materialize_peeling_approximation_general(H);
    testCase.assertGreaterThan(norm(M-M','fro'),1e-2*norm(M,'fro'));
    B = randn(N,4);
    X = solve_peeling_approximation(F,B);
    testCase.verifyLessThan(norm(M*X-B,'fro')/norm(B,'fro'),1e-12);
    testCase.verifyLessThan(norm(A*X-B,'fro')/norm(B,'fro'),1e-4);
    testCase.verifyEqual(F.source_format,'peeling_hodlr_general');
end

function testSolveAfterRecompression(testCase)
    N = 256;
    A = symmetric_matrix(N);
    rng(5,'twister');
    H = adaptive_peeling(@(X)A*X,1e-4,N,8);
    X = randn(N,20);
    Hr = recompress_peeling(H,X,A*X,1e-4);
    testCase.assertLessThan(sum([Hr.levels.rank]),sum([H.levels.rank]));
    F = factorize_peeling_approximation(Hr);
    M = materialize_peeling_approximation(Hr);
    B = randn(N,3);
    testCase.verifyLessThan(norm(M*solve_peeling_approximation(F,B)-B,'fro')/norm(B,'fro'),1e-12);
    % Lower ranks give a smaller factorization.
    testCase.verifyLessThan(F.storage.entries, ...
        factorize_peeling_approximation(H).storage.entries);
end

function testFixedRankApproximationCanBeFactorized(testCase)
    N = 128;
    A = symmetric_matrix(N);
    rng(6,'twister');
    H = fixed_rank_peeling(@(X)A*X,[6 6 6],N);
    F = factorize_peeling_approximation(H);
    M = materialize_peeling_approximation(H);
    B = randn(N,2);
    testCase.verifyLessThan(norm(M*solve_peeling_approximation(F,B)-B,'fro')/norm(B,'fro'),1e-12);
end

function testOneDenseLeafIsADenseSolve(testCase)
    % No accepted level: the approximation is one dense leaf.
    N = 32;
    rng(7,'twister');
    A = randn(N); A = A+A'+2*N*eye(N);
    H = struct('format','peeling_hodlr','N',N, ...
        'levels',struct('size',{},'nb',{},'fullQ',{},'fullHQ',{},'rank',{}), ...
        'diagonal_blocks',{{A}},'leaf_size',N,'L_used',0);
    F = factorize_peeling_approximation(H);
    testCase.verifyTrue(F.root.is_leaf);
    B = randn(N,3);
    testCase.verifyEqual(solve_peeling_approximation(F,B),A\B,'RelTol',1e-12);
    testCase.verifyEqual(F.storage.entries,N^2);
end

function testLevelOfRankZero(testCase)
    % A level without columns contributes nothing, and the solve skips it.
    N = 128;
    A = symmetric_matrix(N);
    rng(8,'twister');
    H = adaptive_peeling(@(X)A*X,1e-6,N,8,struct('max_levels',3));
    testCase.assertEqual(H.L_used,3);
    H.levels(2).fullQ = zeros(N,0);
    H.levels(2).fullHQ = zeros(N,0);
    H.levels(2).rank = 0;
    F = factorize_peeling_approximation(H);
    M = materialize_peeling_approximation(H);
    B = randn(N,2);
    testCase.verifyLessThan(norm(M*solve_peeling_approximation(F,B)-B,'fro')/norm(B,'fro'),1e-12);
end

function testSeveralRightHandSidesAndSparseInput(testCase)
    N = 128;
    A = symmetric_matrix(N);
    rng(9,'twister');
    H = adaptive_peeling(@(X)A*X,1e-6,N,8);
    F = factorize_peeling_approximation(H);
    B = randn(N,6);
    X = solve_peeling_approximation(F,B);
    for k = 1:size(B,2)
        testCase.verifyEqual(solve_peeling_approximation(F,B(:,k)),X(:,k),'RelTol',1e-12);
    end
    testCase.verifyEqual(size(solve_peeling_approximation(F,zeros(N,0))),[N 0]);
    S = speye(N); S = S(:,1:3);
    Xs = solve_peeling_approximation(F,S);
    testCase.verifyFalse(issparse(Xs));
    testCase.verifyEqual(Xs,solve_peeling_approximation(F,full(S)));
end

function testPreconditionerReducesIterations(testCase)
% A loose approximation is a good preconditioner for conjugate gradients.
% The matrix is that of the examples at a smaller size: the inverse of a 2D
% Laplacian restricted to one grid line.
    N = 512; nx = 15;
    T1 = @(m) spdiags(ones(m,1)*[-1 2 -1],-1:1,m,m);
    T = kron(T1(nx),speye(N))+kron(speye(nx),T1(N));
    E = sparse((nx-1)/2*N+(1:N),1:N,1,nx*N,N);
    A = full(E'*(T\E)); A = (A+A')/2;
    rng(10,'twister');
    tol = 1e-2;
    H = adaptive_peeling(@(X)A*X,tol,N,8);
    X = randn(N,20);
    H = recompress_peeling(H,X,A*X,tol);
    % The approximation is loose: its error is not far below the tolerance.
    M = materialize_peeling_approximation(H);
    testCase.assertGreaterThan(norm(A-M,'fro')/norm(A,'fro'),tol/20);
    F = factorize_peeling_approximation(H);
    b = randn(N,1);
    [~,flag0,~,iterations0] = pcg(A,b,1e-10,N);
    [x,flag1,~,iterations1] = pcg(A,b,1e-10,N,@(r)solve_peeling_approximation(F,r));
    testCase.verifyEqual([flag0 flag1],[0 0]);
    testCase.verifyLessThan(iterations1,iterations0/3);
    testCase.verifyLessThan(norm(A*x-b)/norm(b),1e-9);
end

function testFactorizationDoesNotUseRandomNumbers(testCase)
    N = 64;
    A = symmetric_matrix(N);
    rng(11,'twister');
    H = adaptive_peeling(@(X)A*X,1e-4,N,4);
    state = rng;
    F = factorize_peeling_approximation(H);
    solve_peeling_approximation(F,ones(N,1));
    testCase.verifyEqual(rng,state);
end

function testSingularBlockGivesWarning(testCase)
    N = 16;
    H = struct('format','peeling_hodlr','N',N, ...
        'levels',struct('size',[N/2 N/2],'nb',2,'fullQ',[ones(N/2,1); zeros(N/2,1)]/sqrt(N/2), ...
            'fullHQ',[zeros(N/2,1); ones(N/2,1)],'rank',1), ...
        'diagonal_blocks',{{eye(N/2),zeros(N/2)}},'leaf_size',N/2,'L_used',1);
    warning_state = warning('off','MATLAB:singularMatrix');
    restore = onCleanup(@()warning(warning_state));
    F = testCase.verifyWarning(@()factorize_peeling_approximation(H), ...
        'factorize_peeling_approximation:illConditioned');
    testCase.verifyEqual(F.rcond_min,0);
end

function testInputChecks(testCase)
    N = 64;
    A = symmetric_matrix(N);
    rng(12,'twister');
    H = adaptive_peeling(@(X)A*X,1e-4,N,4);
    F = factorize_peeling_approximation(H);
    testCase.verifyError(@()factorize_peeling_approximation(A), ...
        'factorize_peeling_approximation:representation');
    testCase.verifyError(@()factorize_peeling_approximation(F), ...
        'factorize_peeling_approximation:representation');
    broken = H; broken.diagonal_blocks(end) = [];
    testCase.verifyError(@()factorize_peeling_approximation(broken), ...
        'factorize_peeling_approximation:representation');
    testCase.verifyError(@()solve_peeling_approximation(H,ones(N,1)), ...
        'solve_peeling_approximation:representation');
    testCase.verifyError(@()solve_peeling_approximation(F,ones(N+1,1)), ...
        'solve_peeling_approximation:dimension');
end

function A = symmetric_matrix(N)
% Symmetric positive definite, with off-diagonal blocks of low numerical
% rank: a smooth kernel on points of a line plus a multiple of the identity.
    t = (1:N)'/N;
    A = 1./(1+25*(t-t').^2)/N+eye(N);
end

function A = nonsymmetric_matrix(N)
% Nonsingular and not symmetric, with off-diagonal blocks of low numerical
% rank in both directions.
    t = (1:N)'/N;
    A = (1+0.5*sin(3*t)).*exp(-4*abs(t-t'))./(1+t')+eye(N)/2;
end
