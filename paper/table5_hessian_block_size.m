function result = table5_hessian_block_size(opts)
%TABLE5_HESSIAN_BLOCK_SIZE Table 5: block sizes for the Hessian at tolerance 1e-1.
%   Adaptive peeling for the 4096-by-4096 data-misfit Hessian at tolerance
%   1e-1 with block sizes 2, 4, 8, 16. Every run has the intended depth
%   eight, and the rank cutoff is lifted (opts.rank_cutoff = false of
%   ADAPTIVE_PEELING): a level is discarded only if its test still fails
%   when another increment would exceed the sibling-block size. This is the
%   only experiment of the paper without the rank cutoff.
%
%   Per run: accepted depth L, matvecs N_A, ranks and storage without and
%   with recompression, exact errors, and the exact contamination floor of
%   the last level tested (quoted in the text of Section 4.2: 0.115, 0.119,
%   0.025, 0.004).
%
%   Random numbers: rng(101) before every construction; one recompression
%   sample of 20 columns from a stream with seed 201, shared by the runs.
%
%   opts.block_sizes (default [2 4 8 16]) selects a subset; opts.output_dir
%   selects another output folder.
%
%   Output: paper/output/table5_hessian_block_size.csv, compared with the
%   rows "full" at tolerance 0.1 of paper/reference/table5_hessian_block_size.csv.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'block_sizes'), opts.block_sizes = [2 4 8 16]; end
    paths = paper_paths(opts);
    tol = 1e-1; intended_depth = 8;
    timer = tic;
    problem = paper_problem('hessian'); N = problem.size;
    A = dense_matrix(problem.matvec,N); norm_A = norm(A,'fro');
    sample_stream = RandStream('mt19937ar','Seed',201);
    X = randn(sample_stream,N,20); AX = problem.matvec(X);
    rows = {};
    for b = opts.block_sizes
        rng(101,'twister');
        [H,info] = adaptive_peeling(problem.matvec,tol,N,b,struct('max_levels',intended_depth, ...
            'rank_cutoff',false,'level_observer',local_error_observer(A)));
        R = recompress_peeling(H,X,AX,tol);
        last = info.levels(end);
        storage_H = peeling_storage(H); storage_R = peeling_storage(R);
        row = struct('Policy',"full",'Tolerance',tol,'BlockSize',b,'AcceptedDepth',H.L_used, ...
            'Ranks',string(mat2str([H.levels.rank])), ...
            'RecompressedRanks',string(mat2str([R.levels.rank])), ...
            'MatVecs',info.matvecs.total, ...
            'ExactError',exact_error(A,norm_A,@(V) apply_peeling_approximation(H,V)), ...
            'ExactErrorRecompressed',exact_error(A,norm_A,@(V) apply_peeling_approximation(R,V)), ...
            'StoragePercent',storage_H.percent,'StoragePercentRecompressed',storage_R.percent, ...
            'StorageMB',storage_H.megabytes,'StorageMBRecompressed',storage_R.megabytes, ...
            'LastLevel',last.level,'LastStopReason',string(last.stop_reason), ...
            'LastFloor',last.observation.ContaminationFloor);
        rows{end+1} = row; %#ok<AGROW>
        fprintf('b %2d  L %d  N_A %3d  ranks %-28s with recompression %-18s storage %.2f / %.2f MB\n', ...
            b,H.L_used,row.MatVecs,row.Ranks,row.RecompressedRanks,row.StorageMB,row.StorageMBRecompressed);
        fprintf('      exact errors %.3f / %.3f; last level tested: %d, %s, contamination floor %.3f\n', ...
            row.ExactError,row.ExactErrorRecompressed,last.level,last.stop_reason,row.LastFloor);
    end
    T = struct2table([rows{:}]);
    write_results(T,paths,'table5_hessian_block_size.csv');
    comparison = compare_with_reference(T,fullfile(paths.reference,'table5_hessian_block_size.csv'), ...
        {'Policy','Tolerance','BlockSize'},{'AcceptedDepth','Ranks','RecompressedRanks','MatVecs','LastStopReason'}, ...
        {'ExactError','ExactErrorRecompressed','StoragePercent','StoragePercentRecompressed','LastFloor'});
    result = struct('table',T,'comparison',comparison,'seconds',toc(timer));
    fprintf('table5_hessian_block_size: %.0f s\n',result.seconds);
end
