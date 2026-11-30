function tests = test_paper_scripts
% Short versions of two paper scripts reproduce the data of the paper:
% ranks and matvec counts exactly, errors to rounding. The results are
% written to a temporary folder, not to paper/output.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.original_path = path;
    testCase.TestData.original_rng = rng;
    testCase.TestData.output_dir = tempname;
    addpath(fullfile(root,'paper'));
end

function teardownOnce(testCase)
    path(testCase.TestData.original_path);
    rng(testCase.TestData.original_rng);
    if isfolder(testCase.TestData.output_dir)
        rmdir(testCase.TestData.output_dir,'s');
    end
end

function testTable2AtTheSmallestSize(testCase)
    opts = struct('sizes',2^13,'tolerances',[1e-3 1e-14], ...
        'output_dir',testCase.TestData.output_dir);
    evalc('r = table2_schur2d_scaling(opts);');
    verify_comparison(testCase,r.comparison,2);
    testCase.verifyEqual(r.table.ActualConstructionColumns,[232;352]);
    testCase.verifyTrue(isfile(fullfile(opts.output_dir,'table2_schur2d_scaling.csv')));
end

function testTable5AtOneBlockSize(testCase)
    opts = struct('block_sizes',8,'output_dir',testCase.TestData.output_dir);
    evalc('r = table5_hessian_block_size(opts);');
    verify_comparison(testCase,r.comparison,1);
    testCase.verifyEqual(r.table.AcceptedDepth,8);
    testCase.verifyEqual(r.table.MatVecs,208);
    testCase.verifyEqual(r.table.LastFloor,0.0245510746167865,'RelTol',1e-6);
end

function verify_comparison(testCase,comparison,rows)
    testCase.verifyEqual(comparison.rows,rows);
    testCase.verifyEqual(comparison.matched,rows);
    testCase.verifyEqual(comparison.exact_mismatches,0);
    testCase.verifyLessThan(comparison.max_relative_difference,1e-6);
end
