function result = table6_random_samples(opts)
%TABLE6_RANDOM_SAMPLES Table 6: ten runs with new random samples.
%   Adaptive peeling with block size 32 at the tolerances 1e-3, 1e-6, 1e-9,
%   repeated ten times with new random numbers for the construction, the
%   recompression, the diagonal recovery, and the audit:
%     'Hessian'  data-misfit Hessian (Table 6 of the paper)
%     'Schur'    3D Poisson Schur complement (appendix table of the arXiv
%                version, which lists both matrices)
%   Per run: accepted ranks, ranks after recompression, exact errors without
%   and with recompression, audit errors, and matvecs. The script prints the
%   runs grouped by their accepted ranks, as in the paper.
%
%   Random numbers, run t = 1, ..., 10.
%   Hessian: rng(100+t) before the construction (the recovery follows on
%   the same stream); recompression sample of 20 columns from a stream with
%   seed 200+t; audit sample of 20 columns from a stream with seed 400+t.
%   Schur: construction stream with seed 100+t, recovery stream 300+t,
%   recompression sample of 20 columns from stream 200+t, audit sample of
%   64 columns from stream 400+t.
%
%   opts.problems (default {'Hessian','Schur'}), opts.tolerances, and
%   opts.runs (default 1:10) select a subset; opts.output_dir selects
%   another output folder. The Hessian part takes about one minute, the
%   Schur part ten to fifteen.
%
%   Output: paper/output/table6_hessian_runs.csv and table6_schur_runs.csv,
%   compared with the files of the same names in paper/reference. In the
%   CSV files, "Direct" means without recompression and "Refined" with.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'problems'), opts.problems = {'Hessian','Schur'}; end
    if ~isfield(opts,'tolerances'), opts.tolerances = [1e-3 1e-6 1e-9]; end
    if ~isfield(opts,'runs'), opts.runs = 1:10; end
    paths = paper_paths(opts);
    block_size = 32;
    timer = tic; matvec_count = 0; problem = [];
    result = struct('seconds',0);
    exact = {'AcceptedDepth','DirectRanks','RefinedRanks','ConstructionColumns'};
    approx = {'ExactDirect','ExactRefined','AuditDirect','AuditRefined'};

    if any(strcmp(opts.problems,'Hessian'))
        problem = paper_problem('hessian'); N = problem.size;
        A = dense_matrix(problem.matvec,N); norm_A = norm(A,'fro');
        rows = {};
        for t = opts.runs
            for tol = opts.tolerances
                matvec_count = 0;
                rng(100+t,'twister'); build_timer = tic;
                H = adaptive_peeling(@counted,tol,N,block_size);
                build_seconds = toc(build_timer);
                rows{end+1} = finish_run(H,t,tol,20,20,build_seconds); %#ok<AGROW>
            end
        end
        T = struct2table([rows{:}]);
        print_groups('Hessian',T);
        write_results(T,paths,'table6_hessian_runs.csv');
        result.hessian = T;
        result.comparison_hessian = compare_with_reference(T, ...
            fullfile(paths.reference,'table6_hessian_runs.csv'),{'Trial','Tolerance'},exact,approx);
    end

    if any(strcmp(opts.problems,'Schur'))
        problem = paper_problem('schur3d'); N = problem.size;
        step = tic; A = dense_matrix(problem.matvec,N); norm_A = norm(A,'fro');
        fprintf('Schur: N = %d, dense matrix for the exact errors in %.0f s\n',N,toc(step));
        rows = {};
        for tol = opts.tolerances
            for t = opts.runs
                matvec_count = 0;
                streams = struct('construction_stream',RandStream('mt19937ar','Seed',100+t), ...
                    'recovery_stream',RandStream('mt19937ar','Seed',300+t));
                build_timer = tic;
                H = adaptive_peeling(@counted,tol,N,block_size,streams);
                build_seconds = toc(build_timer);
                rows{end+1} = finish_run(H,t,tol,20,64,build_seconds); %#ok<AGROW>
                fprintf('Schur tol %.0e run %2d: ranks %s (%.0f s)\n',tol,t,rows{end}.DirectRanks,build_seconds);
            end
        end
        T = struct2table([rows{:}]);
        print_groups('Schur',T);
        write_results(T,paths,'table6_schur_runs.csv');
        result.schur = T;
        result.comparison_schur = compare_with_reference(T, ...
            fullfile(paths.reference,'table6_schur_runs.csv'),{'Trial','Tolerance'},exact,approx);
    end
    result.seconds = toc(timer);
    fprintf('table6_random_samples: %.0f s\n',result.seconds);

    function row = finish_run(H,t,tol,sample_width,audit_width,build_seconds)
    % Recompression with a new sample, audit with another new sample, exact errors.
        construction_matvecs = matvec_count;
        sample_stream = RandStream('mt19937ar','Seed',200+t);
        X = randn(sample_stream,N,sample_width); AX = problem.matvec(X);
        R = recompress_peeling(H,X,AX,tol);
        audit_stream = RandStream('mt19937ar','Seed',400+t);
        X = randn(audit_stream,N,audit_width); AX = problem.matvec(X);
        row = struct('Trial',t,'Tolerance',tol,'BlockSize',block_size, ...
            'AcceptedDepth',H.L_used,'LeafSize',H.leaf_size, ...
            'DirectRanks',string(mat2str([H.levels.rank])), ...
            'RefinedRanks',string(mat2str([R.levels.rank])), ...
            'RecompressedColumns',sum([R.levels.rank]), ...
            'AuditDirect',sampled_error(AX,apply_peeling_approximation(H,X)), ...
            'AuditRefined',sampled_error(AX,apply_peeling_approximation(R,X)), ...
            'ExactDirect',exact_error(A,norm_A,@(V) apply_peeling_approximation(H,V)), ...
            'ExactRefined',exact_error(A,norm_A,@(V) apply_peeling_approximation(R,V)), ...
            'ConstructionColumns',construction_matvecs,'BuildSeconds',build_seconds,'N',N);
    end

    function Y = counted(X)
        matvec_count = matvec_count+size(X,2);
        Y = problem.matvec(X);
    end
end

function print_groups(name,T)
% The runs of each tolerance, grouped by their accepted ranks.
    fprintf('\n%s: accepted ranks (runs), columns after recompression, exact error without / with recompression\n',name);
    tolerances = unique(T.Tolerance,'stable');
    for i = 1:numel(tolerances)
        rows = T(T.Tolerance == tolerances(i),:);
        [groups,~,index] = unique(rows.DirectRanks,'stable');
        counts = accumarray(index,1);
        [~,order] = sort(counts,'descend');
        for g = order'
            sub = rows(index == g,:);
            fprintf('  tol %.0e  %-26s (%2d)  %s  %s / %s\n',tolerances(i),groups(g),height(sub), ...
                range_text(sub.RecompressedColumns,'%d'),range_text(sub.ExactDirect,'%.2e'), ...
                range_text(sub.ExactRefined,'%.2e'));
        end
        fprintf('  tol %.0e  largest exact error / tolerance: %.3f without, %.3f with recompression\n', ...
            tolerances(i),max(rows.ExactDirect)/tolerances(i),max(rows.ExactRefined)/tolerances(i));
    end
    fprintf('\n');
end

function text = range_text(values,format)
    low = sprintf(format,min(values)); high = sprintf(format,max(values));
    if strcmp(low,high)
        text = low;
    else
        text = [low ' to ' high];
    end
end
