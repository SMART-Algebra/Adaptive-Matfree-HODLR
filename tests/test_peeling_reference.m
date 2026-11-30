function tests = test_peeling_reference
% Adaptive peeling against saved reference outputs, and basic properties of
% the returned representation (see fixtures/README.md).
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
    addpath(fullfile(root,'methods'));
    addpath(genpath(fullfile(root,'problems')));
    data = load(fullfile(root,'tests','fixtures','peeling_dense_baseline.mat'));
    testCase.TestData.references = data.records;
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
end

function testMatchesSavedDenseReferences(testCase)
    for k = 1:numel(testCase.TestData.references)
        reference = testCase.TestData.references{k};
        p = reference.problem;
        [H,columns,~,info] = build_counted(@(X)p.A*X,size(p.A,1),p.tol,p.block_size);
        testCase.verifyEqual(columns,reference.build_columns);
        testCase.verifyEqual(info.matvecs.total,reference.build_columns);
        testCase.verifyEqual(rng,reference.state_after_build);
        testCase.verifyEqual([info.levels.rank],[reference.details.rank]);
        testCase.verifyEqual([info.levels.accepted],[reference.details.accepted]);
        actual = materialize_peeling_approximation(H);
        verify_relative(testCase,actual,reference.H,5e-12);
        testCase.verifyTrue(isstruct(H));
        check_representation(testCase,H,H.N);

        % Recompression keeps the leaves, never raises a rank, and returns
        % the same kind of representation.
        stream = RandStream('mt19937ar','Seed',200);
        X = randn(stream,H.N,8); AX = p.A*X;
        [R,details] = recompress_peeling(H,X,AX,p.tol);
        testCase.verifyEqual(R.diagonal_blocks,H.diagonal_blocks);
        testCase.verifyEqual(details.ranks_after,[R.levels.rank]);
        testCase.verifyTrue(all(details.ranks_after <= details.ranks_before));
        check_representation(testCase,R,R.N);
    end
end

function testApplicationsAreSelfContainedAndAcceptSparseBlocks(testCase)
    p = testCase.TestData.references{1}.problem;
    H = build_counted(@(X)p.A*X,size(p.A,1),p.tol,p.block_size);
    A = materialize_peeling_approximation(H);
    stream = RandStream('mt19937ar','Seed',51);
    X = randn(stream,H.N,3)+1i*randn(stream,H.N,3);
    verify_relative(testCase,apply_peeling_approximation(H,X),A*X,5e-14);
    X = sparse(X);
    verify_relative(testCase,apply_peeling_approximation(H,X),A*X,5e-14);
    testCase.verifySize(apply_peeling_approximation(H,zeros(H.N,0)),[H.N,0]);
end

function testNoAcceptedLevelsAndOddDimension(testCase)
    p = testCase.TestData.references{4}.problem;
    H = build_counted(@(X)p.A*X,size(p.A,1),p.tol,p.block_size);
    testCase.verifyEmpty(H.levels);
    stream = RandStream('mt19937ar','Seed',3);
    X = randn(stream,H.N,2); AX = p.A*X;
    [R,details] = recompress_peeling(H,X,AX,p.tol);
    testCase.verifyEqual(R,H);
    testCase.verifyEmpty(details.ranks_after);
    verify_relative(testCase,apply_peeling_approximation(R,X),AX,5e-14);

    D = (1:17)';
    [odd,~,width,info] = build_counted(@(V)D.*V,17,1e-5,4);
    testCase.verifyEmpty(odd.levels);
    testCase.verifyEqual(info.intended_depth,0);
    testCase.verifyLessThanOrEqual(width,4);
    verify_relative(testCase,materialize_peeling_approximation(odd),diag(D),1e-14);
end

function testZeroOperator(testCase)
    H = build_counted(@(X)zeros(size(X)),64,0.1,4);
    X = ones(64,3);
    testCase.verifyEqual(apply_peeling_approximation(H,X),zeros(64,3));
    R = recompress_peeling(H,X,zeros(64,3),0.1);
    testCase.verifyEqual(apply_peeling_approximation(R,X),zeros(64,3));
    check_representation(testCase,R,R.N);
end

function testLargeStructuredOperatorUsesNarrowBlocks(testCase)
    N = 4096;
    u = linspace(0.1,1,N)'/sqrt(N);
    d = linspace(2,3,N)';
    matvec = @(X)d.*X+u*(u'*X);
    [H,~,width] = build_counted(matvec,N,1e-6,4);
    testCase.verifyLessThanOrEqual(width,4);
    testCase.verifyNotEmpty(H.levels);
    check_representation(testCase,H,N);
    info = whos('H');
    testCase.verifyLessThan(info.bytes,64*N*4*log2(N));
    stream = RandStream('mt19937ar','Seed',99);
    X = randn(stream,N,3);
    verify_relative(testCase,apply_peeling_approximation(H,X),matvec(X),1e-11);
    testCase.verifyError(@()materialize_peeling_approximation(H), ...
        'materialize_peeling_approximation:sizeLimit');
end

function testSchurAndHessianProblems(testCase)
    % Construction, recompression, and an independent audit on two small
    % test problems of the paper. The audit vectors are used neither in the
    % construction nor in the recompression.
    problems = {create_problem('2d_Schur',struct('nx',7,'ny',64)), ...
        create_problem('Hessian',struct('num_elements',7))};
    tol = 0.02;
    for k = 1:numel(problems)
        p = problems{k};
        H = build_counted(p.matvec,p.size,tol,4);
        stream = RandStream('mt19937ar','Seed',14);
        X = randn(stream,p.size,8); AX = p.matvec(X);
        [R,details] = recompress_peeling(H,X,AX,tol);
        testCase.verifyLessThan(details.e0,tol);
        testCase.verifyTrue(all(details.ranks_after <= details.ranks_before));
        stream = RandStream('mt19937ar','Seed',15);
        Xa = randn(stream,p.size,8); AXa = p.matvec(Xa);
        audit = norm(AXa-apply_peeling_approximation(R,Xa),'fro')/norm(AXa,'fro');
        testCase.verifyLessThan(audit,2*tol);
        A = p.matvec(eye(p.size));
        exact = norm(A-materialize_peeling_approximation(R),'fro')/norm(A,'fro');
        testCase.verifyLessThan(exact,2*tol);
    end
end

function testRecompressionRejectsWrongInput(testCase)
    p = testCase.TestData.references{1}.problem;
    H = build_counted(@(X)p.A*X,size(p.A,1),p.tol,p.block_size);
    X = ones(H.N,2);
    testCase.verifyError(@()recompress_peeling(H,X(1:end-1,:),X,0.1),'recompress_peeling:dimension');
    testCase.verifyError(@()recompress_peeling(struct('format','other'),X,X,0.1), ...
        'recompress_peeling:representation');
    testCase.verifyError(@()adaptive_peeling(@(X)X,0.1,64,4,struct('no_such_option',1)), ...
        'adaptive_peeling:unknownOption');
end

function [H,columns,max_width,info] = build_counted(matvec,N,tol,b)
    columns = 0; max_width = 0;
    rng(100,'twister');
    warning_state = warning('off','adaptive_peeling:uncompressedLeaf');
    restore = onCleanup(@()warning(warning_state));
    [H,info] = adaptive_peeling(@counted,tol,N,b);
    function Y = counted(X)
        columns = columns+size(X,2);
        max_width = max(max_width,size(X,2));
        Y = matvec(X);
    end
end

function verify_relative(testCase,actual,expected,tolerance)
    testCase.verifyLessThanOrEqual(norm(actual-expected,'fro'), ...
        tolerance*max(1,norm(expected,'fro')));
end

function check_representation(testCase,value,N)
% The representation holds factors and leaves only: no N-by-N array (except
% the single leaf of an uncompressed result) and no function handle.
    if isstruct(value) && isfield(value,'format') && value.L_used == 0
        testCase.verifyEmpty(value.levels);
        testCase.verifyNumElements(value.diagonal_blocks,1);
        testCase.verifySize(value.diagonal_blocks{1},[N,N]);
        return;
    end
    if isnumeric(value)
        testCase.verifyFalse(isequal(size(value),[N,N]),'Unexpected global dense matrix.');
    elseif isstruct(value)
        fields = fieldnames(value);
        for k = 1:numel(value)
            for j = 1:numel(fields)
                check_representation(testCase,value(k).(fields{j}),N);
            end
        end
    elseif iscell(value)
        for k = 1:numel(value), check_representation(testCase,value{k},N); end
    else
        testCase.verifyFalse(isa(value,'function_handle'),'Representation must not hold a function handle.');
    end
end
