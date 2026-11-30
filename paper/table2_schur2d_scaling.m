function result = table2_schur2d_scaling(opts)
%TABLE2_SCHUR2D_SCALING Table 2: scaling for the 2D Poisson Schur complement.
%   Adaptive peeling with block size 8 for the Schur complement of the 2D
%   Poisson problem on a 51-by-n grid, n = 2^13, ..., 2^16, at the tolerances
%   1e-3, 1e-7, 1e-14. Per run: accepted depth L, ranks without and with
%   recompression, audit errors (20 new Gaussian vectors) without and with
%   recompression, matvecs N_A of the construction, and storage after
%   recompression in MB.
%
%   Random numbers: rng(100) before every construction; the 20 vectors of
%   the recompression follow on the same stream; the audit vectors come
%   from a separate stream with seed 200.
%
%   opts.sizes (default 2.^(13:16)) and opts.tolerances (default
%   [1e-3 1e-7 1e-14]) select a subset, for example
%   table2_schur2d_scaling(struct('sizes',2^13)) for a short run.
%
%   Output: paper/output/table2_schur2d_scaling.csv, compared with
%   paper/reference/table2_schur2d_scaling.csv. opts.output_dir selects
%   another output folder.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'sizes'), opts.sizes = 2.^(13:16); end
    if ~isfield(opts,'tolerances'), opts.tolerances = [1e-3 1e-7 1e-14]; end
    paths = paper_paths(opts);
    block_size = 8; num_test_vectors = 20;
    timer = tic; rows = {}; matvec_count = 0;
    for N = opts.sizes
        problem = paper_problem('schur2d',N);
        for tol = opts.tolerances
            matvec_count = 0;
            rng(100,'twister'); build_timer = tic;
            H = adaptive_peeling(@counted,tol,N,block_size);
            build_seconds = toc(build_timer);
            construction_matvecs = matvec_count;
            X = randn(N,num_test_vectors); AX = problem.matvec(X);
            R = recompress_peeling(H,X,AX,tol);
            audit_stream = RandStream('mt19937ar','Seed',200);
            X = randn(audit_stream,N,num_test_vectors); AX = problem.matvec(X);
            audit_before = sampled_error(AX,apply_peeling_approximation(H,X));
            audit_after  = sampled_error(AX,apply_peeling_approximation(R,X));
            storage = peeling_storage(R);
            rows{end+1} = struct('N',N,'Tolerance',tol,'BlockSize',block_size, ...
                'AcceptedDepth',H.L_used, ...
                'AcceptedRanks',string(mat2str([H.levels.rank])), ...
                'RefinedRanks',string(mat2str([R.levels.rank])), ...
                'AuditBefore',audit_before,'AuditAfter',audit_after, ...
                'ActualConstructionColumns',construction_matvecs, ...
                'StorageMBRefined',storage.megabytes,'BuildSeconds',build_seconds); %#ok<AGROW>
            ranks = [H.levels.rank]; recompressed = [R.levels.rank];
            fprintf(['tol %.0e  n 2^%-2d  L %2d  rank %2d-%-2d  with recompression %2d-%-2d  ', ...
                'audit %.2e / %.2e  N_A %3d  %5.2f MB  (%.0f s)\n'],tol,log2(N),H.L_used, ...
                min(ranks),max(ranks),min(recompressed),max(recompressed), ...
                audit_before,audit_after,construction_matvecs,storage.megabytes,build_seconds);
            clear H R
        end
    end
    T = struct2table([rows{:}]);
    write_results(T,paths,'table2_schur2d_scaling.csv');
    comparison = compare_with_reference(T,fullfile(paths.reference,'table2_schur2d_scaling.csv'), ...
        {'N','Tolerance'},{'AcceptedRanks','RefinedRanks','ActualConstructionColumns'}, ...
        {'AuditBefore','AuditAfter','StorageMBRefined'});
    result = struct('table',T,'comparison',comparison,'seconds',toc(timer));
    fprintf('table2_schur2d_scaling: %.0f s\n',result.seconds);

    function Y = counted(X)
        matvec_count = matvec_count+size(X,2);
        Y = problem.matvec(X);
    end
end
