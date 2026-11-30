function tests = test_examples
% Every script in examples/ runs and meets its tolerance.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.root = root;
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
end

function testSetupFindsRepositoryEntryPoints(testCase)
    before_rng = rng;
    addpath(testCase.TestData.root);
    root = setup_hodlr;
    testCase.verifyEqual(root,testCase.TestData.root);
    for name = {'create_problem','adaptive_peeling','adaptive_peeling_general', ...
            'recompress_peeling','apply_peeling_approximation','peeling_storage', ...
            'factorize_peeling_approximation','solve_peeling_approximation', ...
            'fixed_rank_peeling','adaptive_randqb','make_hessian_operator','make_schur_operator'}
        testCase.verifyTrue(startsWith(which(name{1}),[root filesep]));
    end
    testCase.verifyEqual(rng,before_rng);
end

function testSymmetricExample(testCase)
    r = run_example(testCase,'example_symmetric');
    testCase.verifyGreaterThan(r.H.L_used,3);
    testCase.verifyLessThan(r.rec.e0,r.tol);
    testCase.verifyLessThan(r.audit_error,1.1*r.tol);
    testCase.verifyLessThanOrEqual([r.Hr.levels.rank],[r.H.levels.rank]);
    testCase.verifyLessThan(r.storage.percent,10);
    testCase.verifyLessThan(norm(r.y-r.matvec(r.x))/norm(r.y),10*r.tol);
    testCase.verifyEqual(r.info.matvecs.total, ...
        2*sum([r.H.levels.rank])+r.H.L_used*r.b+r.H.leaf_size);
end

function testNonsymmetricExample(testCase)
    r = run_example(testCase,'example_nonsymmetric');
    testCase.verifyGreaterThan(r.H.L_used,3);
    testCase.verifyLessThan(r.audit_error,1.1*r.tol);
    testCase.verifyLessThan(r.audit_error_t,1.1*r.tol);
    testCase.verifyLessThan(norm(r.y-r.matvec(r.x))/norm(r.y),10*r.tol);
    testCase.verifyLessThan(norm(r.yt-r.matvec_t(r.x))/norm(r.yt),10*r.tol);
    % The handles are a matrix and its transpose.
    stream = RandStream('mt19937ar','Seed',1);
    u = randn(stream,r.n,1); v = randn(stream,r.n,1);
    testCase.verifyEqual(v'*r.matvec(u),u'*r.matvec_t(v),'RelTol',1e-10);
end

function testOrderingExample(testCase)
    r = run_example(testCase,'example_ordering');
    testCase.verifyGreaterThan(r.H.L_used,r.H_given.L_used);
    testCase.verifyLessThan(r.info.matvecs.total,r.info_given.matvecs.total);
    testCase.verifyLessThan(r.storage.percent,r.storage_given.percent/2);
    testCase.verifyLessThan(r.exact_error,1.1*r.tol);
    testCase.verifyLessThan(r.audit_error,1.1*r.tol);
    testCase.verifyLessThan(r.apply_error,1.1*r.tol);
end

function testSolveExample(testCase)
    r = run_example(testCase,'example_solve');
    % Direct solve with the approximation at the tight tolerance.
    testCase.verifyLessThan(r.direct_residual,10*r.tol);
    testCase.verifyLessThan(r.direct_error,100*r.tol);
    testCase.verifyLessThan(norm(apply_peeling_approximation(r.Hr,r.x)-r.rhs)/norm(r.rhs),1e-12);
    % Preconditioned conjugate gradients with the loose approximation.
    testCase.verifyEqual([r.flag_pcg r.flag_cg],[0 0]);
    testCase.verifyLessThan(r.iterations_pcg,r.iterations_cg/5);
    testCase.verifyLessThan(r.pcg_residual,1e-11);
    testCase.verifyLessThan(sum([r.Hr_loose.levels.rank]),sum([r.Hr.levels.rank]));
end

function testReadmeExampleIsTheSymmetricExample(testCase)
    % The first MATLAB block after the heading "A first example" of the
    % README consists of lines of examples/example_symmetric.m, in order.
    readme = fileread(fullfile(testCase.TestData.root,'README.md'));
    start = strfind(readme,'## A first example');
    testCase.assertNotEmpty(start);
    blocks = regexp(readme(start(1):end),'```matlab\n(.*?)\n```','tokens','once');
    testCase.assertNotEmpty(blocks);
    readme_lines = strtrim(splitlines(string(blocks{1})));
    readme_lines = readme_lines(readme_lines ~= "");
    example = fileread(fullfile(testCase.TestData.root,'examples','example_symmetric.m'));
    example_lines = strtrim(splitlines(string(example)));
    position = 0;
    for k = 1:numel(readme_lines)
        found = find(example_lines(position+1:end) == readme_lines(k),1);
        testCase.assertNotEmpty(found,sprintf('README line not in the example: %s',readme_lines(k)));
        position = position+found;
    end
    testCase.verifyGreaterThan(numel(readme_lines),15);
end

function workspace = run_example(testCase,name)
% Run an example script in this function's workspace and return its variables.
    example_file = fullfile(testCase.TestData.root,'examples',[name '.m']);
    evalc('run(example_file)');
    clear testCase name example_file
    names = who;
    workspace = struct();
    for k = 1:numel(names)
        workspace.(names{k}) = eval(names{k});
    end
end
