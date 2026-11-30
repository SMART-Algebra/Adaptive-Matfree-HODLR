function tests = test_schur_problems
% The matrix-free Schur complements against explicitly formed matrices.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    addpath(genpath(fullfile(root,'problems')));
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
end

function testPoisson2d(testCase)
    p = create_problem('2d_Schur',struct('nx',7,'ny',32));
    [A,I1,I2,I3] = poisson_2d_matrix(7,32);
    S = dense_schur(A,I1,I2,I3);
    testCase.verifyEqual(p.size,32);
    verify_relative(testCase,p.matvec(eye(32)),S,1e-12);
    verify_relative(testCase,S,S',1e-12);
end

function testPoisson3dWithBothSubdomainSolvers(testCase)
    geometry = struct('nx',7,'ny',8,'nz',8,'leaf_size',4);
    p = create_problem('3d_Schur',geometry);
    [A,I1,I2,I3] = poisson_3d_matrix(7,8,8);
    S = dense_schur(A,I1,I2,I3);
    q = p.permutation;
    testCase.verifyEqual(sort(q),(1:64)');
    verify_relative(testCase,p.matvec(eye(64)),S(q,q),1e-12);
    geometry.subdomain_solver = 'cholesky';
    pc = create_problem('3d_Schur',geometry);
    verify_relative(testCase,pc.matvec(eye(64)),S(q,q),1e-12);
end

function testConvectionDiffusion3dAndItsTranspose(testCase)
    p = create_problem('3d_ConvDiff_Schur',struct('nx',7,'ny',8,'nz',8,'leaf_size',4,'peclet',0.5));
    [A,I1,I2,I3] = convection_diffusion_3d_matrix(7,8,8,0.5);
    S = dense_schur(A,I1,I2,I3);
    q = p.permutation;
    testCase.verifyGreaterThan(norm(S-S','fro')/norm(S,'fro'),1e-2);   % nonsymmetric
    verify_relative(testCase,p.matvec(eye(64)),S(q,q),1e-12);
    verify_relative(testCase,p.matvec_transpose(eye(64)),S(q,q)',1e-12);
end

function testDefaultsAreThoseOfThePaper(testCase)
    p = create_problem('3d_Schur',struct('nx',5,'ny',8));
    testCase.verifyEqual([p.ny,p.nz,p.leaf_size],[8,8,16]);
    testCase.verifyError(@()create_problem('no_such_problem'),'create_problem:name');
end

function S = dense_schur(A,I1,I2,I3)
    A11 = full(A(I1,I1)); A22 = full(A(I2,I2));
    S = full(A(I3,I3)) - full(A(I3,I1))*(A11\full(A(I1,I3))) - full(A(I3,I2))*(A22\full(A(I2,I3)));
end

function verify_relative(testCase,actual,expected,tolerance)
    testCase.verifyLessThanOrEqual(norm(actual-expected,'fro'), ...
        tolerance*max(1,norm(expected,'fro')));
end
