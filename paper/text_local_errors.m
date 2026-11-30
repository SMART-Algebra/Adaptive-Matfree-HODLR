function result = text_local_errors(opts)
%TEXT_LOCAL_ERRORS Exact local errors of the accepted levels, quoted in Section 4.2.
%   A level is accepted when its error estimate is at most the tolerance.
%   This script compares the tolerance with the exact value of the estimated
%   quantity (the local error with the inherited errors of the coarser
%   levels, see LOCAL_ERROR_OBSERVER in paper/private) for the Hessian.
%
%   Part 'b32': the thirty constructions of the ten-run experiment (block
%   size 32, tolerances 1e-3, 1e-6, 1e-9, rng(seed) with seed = 101, ...,
%   110). The paper quotes: 156 of the 158 accepted levels have an exact
%   local error of at most the tolerance; the two exceptions are level 4 of
%   two runs at 1e-6, with 1.19 and 1.11 times the tolerance, and the
%   contamination floors of their discarded fifth levels are 0.95 and 0.89
%   times the tolerance.
%
%   Part 'small': ten runs per block size 2, 4, 8 at tolerance 1e-1 with
%   intended depth eight and the default rank cutoff (construction stream
%   with seed 101, ..., 110, recovery stream with seed 301, ..., 310). The
%   paper quotes the accepted levels above the tolerance: 16 of 64 for
%   b = 2, 2 of 71 for b = 4, none of 80 for b = 8.
%
%   opts.parts (default {'b32','small'}) selects a part; opts.output_dir
%   selects another output folder.
%
%   Output: paper/output/text_local_errors_b32.csv and
%   text_local_errors_small_blocks.csv, compared with the files of the same
%   names in paper/reference.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'parts'), opts.parts = {'b32','small'}; end
    paths = paper_paths(opts);
    timer = tic;
    problem = paper_problem('hessian'); N = problem.size;
    A = dense_matrix(problem.matvec,N);
    result = struct('seconds',0);
    seeds = 101:110;

    if any(strcmp(opts.parts,'b32'))
        rows = {};
        for seed = seeds
            for tol = [1e-3 1e-6 1e-9]
                rng(seed,'twister');
                [~,info] = adaptive_peeling(problem.matvec,tol,N,32, ...
                    struct('level_observer',local_error_observer(A)));
                rows = [rows, level_rows(info,seed,tol,32)]; %#ok<AGROW>
            end
        end
        T = struct2table([rows{:}]);
        accepted = T(T.Accepted == 1,:);
        ratio = accepted.ExactLocalError./accepted.Threshold;
        fprintf('\nBlock size 32, tolerances 1e-3, 1e-6, 1e-9, ten runs each:\n');
        fprintf('  %d accepted levels, %d with exact local error at most the tolerance\n', ...
            height(accepted),sum(ratio <= 1));
        for i = find(ratio > 1)'
            next = T(T.Seed == accepted.Seed(i) & T.Tolerance == accepted.Tolerance(i) ...
                & T.Level == accepted.Level(i)+1,:);
            fprintf('  seed %d, tol %.0e, level %d: exact local error %.2f times the tolerance', ...
                accepted.Seed(i),accepted.Tolerance(i),accepted.Level(i),ratio(i));
            if height(next) == 1 && next.Accepted == 0
                fprintf('; level %d discarded, contamination floor %.2f times the tolerance', ...
                    next.Level,next.ContaminationFloor/next.Threshold);
            end
            fprintf('\n');
        end
        write_results(T,paths,'text_local_errors_b32.csv');
        result.b32 = T;
        result.comparison_b32 = compare_with_reference(T, ...
            fullfile(paths.reference,'text_local_errors_b32.csv'),{'Seed','Tolerance','Level'}, ...
            {'Rank','Accepted'},{'SketchError','ContaminationFloor','ExactLocalError'});
    end

    if any(strcmp(opts.parts,'small'))
        tol = 1e-1; rows = {};
        for b = [2 4 8]
            for seed = seeds
                streams = struct('max_levels',8,'max_leaf_size',N, ...
                    'construction_stream',RandStream('mt19937ar','Seed',seed), ...
                    'recovery_stream',RandStream('mt19937ar','Seed',seed+200), ...
                    'level_observer',local_error_observer(A));
                [~,info] = adaptive_peeling(problem.matvec,tol,N,b,streams);
                rows = [rows, level_rows(info,seed,tol,b)]; %#ok<AGROW>
            end
        end
        T = struct2table([rows{:}]);
        fprintf('\nTolerance 1e-1, intended depth 8, ten runs per block size:\n');
        for b = [2 4 8]
            accepted = T(T.BlockSize == b & T.Accepted == 1,:);
            ratio = accepted.ExactLocalError./accepted.Threshold;
            fprintf('  b = %d: %d accepted levels, %d above the tolerance (largest ratio %.2f)\n', ...
                b,height(accepted),sum(ratio > 1),max(ratio));
        end
        write_results(T,paths,'text_local_errors_small_blocks.csv');
        result.small = T;
        result.comparison_small = compare_with_reference(T, ...
            fullfile(paths.reference,'text_local_errors_small_blocks.csv'),{'BlockSize','Seed','Level'}, ...
            {'Rank','Accepted'},{'SketchError','ContaminationFloor','ExactLocalError'});
    end
    result.seconds = toc(timer);
    fprintf('text_local_errors: %.0f s\n',result.seconds);
end

function rows = level_rows(info,seed,tol,b)
% One row per attempted level of one construction.
    rows = cell(1,numel(info.levels));
    for k = 1:numel(info.levels)
        v = info.levels(k); o = v.observation;
        rows{k} = struct('Seed',seed,'Tolerance',tol,'BlockSize',b,'Level',v.level, ...
            'Rank',v.rank,'Accepted',double(v.accepted),'StopReason',string(v.stop_reason), ...
            'SketchError',v.error_estimate,'Threshold',tol, ...
            'TargetNorm',o.TargetNorm,'ContaminationNorm',o.ContaminationNorm, ...
            'ContaminationFloor',o.ContaminationFloor, ...
            'SiblingRelativeError',o.SiblingError/o.TargetNorm, ...
            'ExactLocalError',o.ExactLocalError);
    end
end
