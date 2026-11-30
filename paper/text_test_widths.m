function result = text_test_widths(opts)
%TEXT_TEST_WIDTHS Sufficient widths of the tests, quoted in Section 4.
%   The certification theorem of the paper gives a number of random vectors
%   per test that is sufficient: 8*log(2T/delta)/rho, where rho is a
%   stable-rank quantity of the matrix under test, T bounds the number of
%   tests, and delta is the failure probability (T = 64, delta = 0.1 in the
%   paper). This script computes rho at every test of the runs with block
%   size 32 and seed 101:
%     Hessian                    tolerances 1e-6, 1e-3, 1e-9
%     3D Poisson Schur complement tolerances 1e-6, 1e-2, 1e-10
%   and prints the numbers quoted in the paper: rho between 1.04 and 1.24
%   and sufficient widths between 46 and 56 for the Hessian; rho between
%   1.7 and 40 for the Schur complement, where the width 32 is sufficient
%   at 52 of the 56 tests.
%
%   At a test of level l with k columns, let A_l be the left-right sibling
%   blocks of the matrix minus the accepted coarser levels (the matrix that
%   the test samples), and D = A_l minus the approximation under test. Then
%     srA, srD  stable ranks ||.||_F^2/||.||_2^2 of A_l and D
%     rho       min(srA, srD)
%     true_err  ||D||_F/||A_l||_F, the exact value of the error estimate
%   The approximation under an earlier test consists of the first k columns
%   of the final factors of the level. The dense matrix is used for these
%   diagnostics only.
%
%   opts.problems (default {'Hessian','3d_Schur'}) selects a subset;
%   opts.output_dir selects another output folder.
%
%   Output: paper/output/text_test_widths.csv, compared with
%   paper/reference/text_test_widths.csv.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'problems'), opts.problems = {'Hessian','3d_Schur'}; end
    paths = paper_paths(opts);
    cases = {'Hessian','hessian',[1e-6 1e-3 1e-9]; '3d_Schur','schur3d',[1e-6 1e-2 1e-10]};
    block_size = 32;
    width_constant = 8*log(2*64/0.1);          % 8 log(2T/delta) with T = 64, delta = 0.1
    timer = tic; rows = {}; residual = []; name = ''; tol = NaN; N = 0;
    for c = 1:size(cases,1)
        name = cases{c,1};
        if ~any(strcmp(opts.problems,name)), continue; end
        problem = paper_problem(cases{c,2}); N = problem.size;
        step = tic; A = dense_matrix(problem.matvec,N);
        fprintf('%s: N = %d, dense matrix in %.0f s\n',name,N,toc(step));
        for tol = cases{c,3}
            residual = A;                      % the matrix minus the accepted levels
            rng(101,'twister'); step = tic;
            H = adaptive_peeling(problem.matvec,tol,N,block_size,struct('level_observer',@observe));
            fprintf('%s tol %.0e: L %d, ranks %s (%.0f s)\n',name,tol,H.L_used,mat2str([H.levels.rank]),toc(step));
        end
    end
    T = struct2table([rows{:}]);
    fprintf('\n8 log(2T/delta) = %.2f\n',width_constant);
    for c = 1:size(cases,1)
        sub = T(T.problem == cases{c,1},:);
        if isempty(sub), continue; end
        sufficient = width_constant./sub.rho;
        enough = sufficient <= block_size;
        passed = sub.passed == 1;
        fprintf('%s, block size %d: %d tests, %d passed\n',cases{c,1},block_size,height(sub),sum(passed));
        fprintf('  rho between %.2f and %.2f; sufficient width between %.1f and %.1f\n', ...
            min(sub.rho),max(sub.rho),min(sufficient),max(sufficient));
        fprintf('  width %d sufficient at %d tests, %d of them passed\n',block_size,sum(enough),sum(enough & passed));
    end
    write_results(T,paths,'text_test_widths.csv');
    comparison = compare_with_reference(T,fullfile(paths.reference,'text_test_widths.csv'), ...
        {'problem','tol','b','level','k'},{'passed','level_accepted'},{'true_err','srA','srD','rho'});
    result = struct('table',T,'comparison',comparison,'seconds',toc(timer));
    fprintf('text_test_widths: %.0f s\n',result.seconds);

    function observation = observe(factors,record)
        s = factors.size(1); nb = factors.nb;
        odd = false(N,1);
        for q = 1:2:nb, odd((q-1)*s+(1:s)) = true; end
        ALR = residual(odd,~odd);              % left-right blocks under test
        fA = norm(ALR,'fro'); sA = norm(ALR);
        kfinal = size(factors.fullQ,2);
        for k = block_size:block_size:kfinal
            D = ALR;
            for q = 1:2:nb
                left = (q-1)*s+(1:s); right = q*s+(1:s); loc = ((q-1)/2)*s+(1:s);
                D(loc,loc) = D(loc,loc) - factors.fullQ(left,1:k)*factors.fullHQ(right,1:k)';
            end
            fD = norm(D,'fro'); sD = norm(D);
            srA = fA^2/sA^2; srD = fD^2/sD^2;
            rows{end+1} = struct('problem',string(name),'tol',tol,'b',block_size, ...
                'level',record.level,'k',k,'passed',double(record.accepted && k == kfinal), ...
                'level_accepted',double(record.accepted),'true_err',fD/fA, ...
                'srA',srA,'srD',srD,'rho',min(srA,srD), ...
                'final_sketch_err',record.error_estimate); %#ok<AGROW>
        end
        if record.accepted
            for q = 1:2:nb
                left = (q-1)*s+(1:s); right = q*s+(1:s);
                P = factors.fullQ(left,:)*factors.fullHQ(right,:)';
                residual(left,right) = residual(left,right) - P;
                residual(right,left) = residual(right,left) - P';
            end
        end
        observation = [];
    end
end
