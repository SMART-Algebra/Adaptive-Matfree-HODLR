function result = table4_fixed_rank(opts)
%TABLE4_FIXED_RANK Table 4: adaptive peeling against peeling with prescribed ranks.
%   3D Poisson Schur complement (N = 4096), block size 32, tolerances 1e-2,
%   1e-6, 1e-10, 1e-14, without recompression. For each tolerance:
%     Adaptive / direct         adaptive peeling, accepted ranks r_l
%     Fixed / factor_1.0        fixed-rank peeling with the ranks r_l
%     Fixed / constant_max      one rank for all levels, max_l r_l, capped at
%                               the sibling-block size
%     Fixed / constant_mean     one rank for all levels, the rounded mean of r_l
%   Per run: matvecs N_A, exact error, and an audit error.
%
%   Random numbers: rng(101) before every construction; audit sample of 20
%   columns from a stream with seed 401.
%
%   opts.tolerances selects a subset; opts.output_dir selects another
%   output folder.
%
%   Output: paper/output/table4_fixed_rank.csv, compared with
%   paper/reference/table4_fixed_rank.csv (that file also holds schedules
%   that the paper does not report).
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'tolerances'), opts.tolerances = [1e-2 1e-6 1e-10 1e-14]; end
    paths = paper_paths(opts);
    block_size = 32; num_test_vectors = 20;
    timer = tic;
    problem = paper_problem('schur3d'); N = problem.size;
    step = tic; S = dense_matrix(problem.matvec,N); norm_S = norm(S,'fro');
    fprintf('N = %d, dense matrix for the exact errors in %.0f s\n',N,toc(step));
    audit_stream = RandStream('mt19937ar','Seed',401);
    X_audit = randn(audit_stream,N,num_test_vectors); AX_audit = S*X_audit;
    rows = {}; matvec_count = 0;
    for tol = opts.tolerances
        matvec_count = 0; rng(101,'twister'); build_timer = tic;
        H = adaptive_peeling(@counted,tol,N,block_size);
        accepted_ranks = [H.levels.rank];
        add_row('Adaptive','direct',accepted_ranks,H,toc(build_timer));
        sibling_sizes = N./2.^(1:numel(accepted_ranks));   % a constant rank is capped at the block size
        schedules = {'factor_1.0',    accepted_ranks; ...
                     'constant_max',  min(max(accepted_ranks),sibling_sizes); ...
                     'constant_mean', min(round(mean(accepted_ranks)),sibling_sizes)};
        for k = 1:size(schedules,1)
            matvec_count = 0; rng(101,'twister'); build_timer = tic;
            F = fixed_rank_peeling(@counted,schedules{k,2},N,struct('probe_width',block_size));
            add_row('Fixed',schedules{k,1},schedules{k,2},F,toc(build_timer));
        end
    end
    T = struct2table([rows{:}]);
    write_results(T,paths,'table4_fixed_rank.csv');
    comparison = compare_with_reference(T,fullfile(paths.reference,'table4_fixed_rank.csv'), ...
        {'Tolerance','Method','Schedule'},{'Ranks','Depth','Columns'},{'ExactError','AuditError'});
    result = struct('table',T,'comparison',comparison,'seconds',toc(timer));
    fprintf('table4_fixed_rank: %.0f s\n',result.seconds);

    function add_row(method,schedule,ranks,approximation,seconds)
        exact = exact_error(S,norm_S,@(V) apply_peeling_approximation(approximation,V));
        audit = sampled_error(AX_audit,apply_peeling_approximation(approximation,X_audit));
        rows{end+1} = struct('Tolerance',tol,'Method',string(method),'Schedule',string(schedule), ...
            'Ranks',string(mat2str(ranks)),'Depth',approximation.L_used, ...
            'LeafSize',approximation.leaf_size,'Columns',matvec_count, ...
            'AuditError',audit,'ExactError',exact,'BuildSeconds',seconds);
        fprintf('tol %.0e  %-8s %-13s ranks %-26s N_A %4d  exact error %.2e  (%.0f s)\n', ...
            tol,method,schedule,mat2str(ranks),matvec_count,exact,seconds);
    end

    function Y = counted(X)
        matvec_count = matvec_count+size(X,2);
        Y = problem.matvec(X);
    end
end
