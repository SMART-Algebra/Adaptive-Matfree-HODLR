function tests = test_adaptive_peeling_general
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

function testSymmetricInputMatchesDenseReference(testCase)
    rng(7);
    [A, I1, I2, I3] = poisson_2d_matrix(7, 256);
    S = dense_schur(A, I1, I2, I3);
    mv = @(X) S*X;
    H = adaptive_peeling_general(mv, mv, 1e-6, 256, 8);
    Ht = materialize_peeling_approximation_general(H);
    err = norm(S - Ht,'fro')/norm(S,'fro');
    testCase.verifyLessThan(err, 1e-4);
end

function testNonsymmetricInputMatchesDenseReference(testCase)
    rng(11);
    [A, I1, I2, I3] = convection_diffusion_2d_matrix(7, 256, 0.5);
    S = dense_schur(A, I1, I2, I3);
    testCase.verifyGreaterThan(norm(S - S','fro')/norm(S,'fro'), 1e-2);  % genuinely nonsymmetric
    [mv, mvt] = schur_complement_operator_lu(A, I1, I2, I3);
    X = randn(256, 5);
    testCase.verifyLessThan(norm(mv(X) - S*X,'fro')/norm(S*X,'fro'), 1e-10);
    testCase.verifyLessThan(norm(mvt(X) - S'*X,'fro')/norm(S'*X,'fro'), 1e-10);
    forward = 0; transposed = 0;
    function Y = counted(X), forward = forward + size(X,2); Y = mv(X); end
    function Y = counted_t(X), transposed = transposed + size(X,2); Y = mvt(X); end
    [H, info] = adaptive_peeling_general(@counted, @counted_t, 1e-6, 256, 8);
    Ht = materialize_peeling_approximation_general(H);
    err = norm(S - Ht,'fro')/norm(S,'fro');
    testCase.verifyLessThan(err, 1e-4);
    % the routine reports the matvecs that it used and one record per level
    testCase.verifyEqual(info.matvecs.forward, forward);
    testCase.verifyEqual(info.matvecs.transpose, transposed);
    testCase.verifyEqual(info.matvecs.total, forward + transposed);
    testCase.verifyEqual(info.accepted_depth, H.L_used);
    accepted = [info.levels.accepted];
    testCase.verifyEqual([info.levels(accepted).rank], [H.levels.rank]);
    % transpose apply is consistent with the materialized approximation
    Yt = apply_peeling_approximation_general(H, X, 'transpose');
    testCase.verifyLessThan(norm(Yt - Ht'*X,'fro')/norm(Ht'*X,'fro'), 1e-12);
end

function testSymmetricCodeFailsOnNonsymmetricInput(testCase)
    rng(11);
    [A, I1, I2, I3] = convection_diffusion_2d_matrix(7, 256, 0.5);
    S = dense_schur(A, I1, I2, I3);
    mv = @(X) S*X;
    % The symmetric routine models H(beta,alpha) as H(alpha,beta)', which is
    % wrong here; its one-sided test therefore never passes, every level is
    % rejected at the half-rank cutoff, and it falls back to one dense leaf
    % (exact, but no compression). The general routine compresses.
    warning('off','adaptive_peeling:uncompressedLeaf');
    Hs = adaptive_peeling(mv, 1e-6, 256, 8);
    warning('on','adaptive_peeling:uncompressedLeaf');
    testCase.verifyEqual(Hs.L_used, 0);
    [mvS, mvSt] = deal(mv, @(X) S'*X);
    Hg = adaptive_peeling_general(mvS, mvSt, 1e-6, 256, 8);
    testCase.verifyGreaterThanOrEqual(Hg.L_used, 1);
end

function testRecompressionKeepsTheToleranceOnANonsymmetricMatrix(testCase)
    rng(12);
    [A, I1, I2, I3] = convection_diffusion_2d_matrix(7, 256, 0.5);
    S = dense_schur(A, I1, I2, I3);
    tol = 1e-6;
    H = adaptive_peeling_general(@(X) S*X, @(X) S'*X, tol, 256, 8);
    stream = RandStream('mt19937ar','Seed',13);
    X = randn(stream, 256, 20);
    [R, info] = recompress_peeling_general(H, X, S*X, tol);
    testCase.verifyEqual(info.ranks_after, [R.levels.rank]);
    testCase.verifyTrue(all(info.ranks_after <= info.ranks_before));
    testCase.verifyLessThan(sum(info.ranks_after), sum(info.ranks_before));
    testCase.verifyEqual(R.diagonal_blocks, H.diagonal_blocks);
    err = norm(S - materialize_peeling_approximation_general(R),'fro')/norm(S,'fro');
    testCase.verifyLessThan(err, 1.1*tol);
    testCase.verifyLessThan(peeling_storage(R).entries, peeling_storage(H).entries);
end
