function result = table3_schur3d_two_operators(opts)
%TABLE3_SCHUR3D_TWO_OPERATORS Table 3: 3D Poisson and convection-diffusion.
%   Adaptive peeling with block size 32 for the 4096-by-4096 Schur
%   complements of the 3D Poisson problem (symmetric construction) and of
%   the 3D convection-diffusion problem (general construction, rank cutoff
%   at half the sibling-block size), at the tolerances 1e-2, 1e-6, 1e-10,
%   1e-14. Per run: ranks, exact errors, and storage without and with
%   recompression, and the matvecs of the construction (with the matrix and,
%   for the general construction, with its transpose).
%
%   Random numbers: rng(101) before every construction; recompression
%   sample of 20 columns from a stream with seed 201; audit sample of 20
%   columns from a stream with seed 401. The dense matrices are formed for
%   the exact errors only.
%
%   opts.operators (default {'Poisson','ConvDiff'}) and opts.tolerances
%   select a subset. opts.output_dir selects another output folder.
%
%   Output: paper/output/table3_schur3d_two_operators.csv, compared with
%   paper/reference/table3_schur3d_two_operators.csv. In the CSV files,
%   "Direct" means without recompression and "Refined" with recompression.
    if nargin < 1, opts = struct(); end
    if ~isfield(opts,'operators'), opts.operators = {'Poisson','ConvDiff'}; end
    if ~isfield(opts,'tolerances'), opts.tolerances = [1e-2 1e-6 1e-10 1e-14]; end
    paths = paper_paths(opts);
    block_size = 32; num_test_vectors = 20;
    timer = tic; rows = {}; forward = 0; transposed = 0;
    for o = 1:numel(opts.operators)
        name = opts.operators{o};
        switch name
            case 'Poisson',  problem = paper_problem('schur3d');    routine = 'symmetric';
            case 'ConvDiff', problem = paper_problem('convdiff3d'); routine = 'general';
            otherwise, error('Unknown operator "%s".',name);
        end
        N = problem.size;
        step = tic; S = dense_matrix(problem.matvec,N); norm_S = norm(S,'fro');
        fprintf('%s: N = %d, dense matrix for the exact errors in %.0f s\n',name,N,toc(step));
        for tol = opts.tolerances
            forward = 0; transposed = 0;
            rng(101,'twister'); build_timer = tic;
            if strcmp(routine,'symmetric')
                H = adaptive_peeling(@counted,tol,N,block_size);
            else
                H = adaptive_peeling_general(@counted,@counted_transpose,tol,N,block_size, ...
                    struct('cutoff_fraction',0.5));
            end
            build_seconds = toc(build_timer);
            sample_stream = RandStream('mt19937ar','Seed',201);
            X = randn(sample_stream,N,num_test_vectors); AX = problem.matvec(X);
            if strcmp(routine,'symmetric')
                R = recompress_peeling(H,X,AX,tol);
                apply_H = @(V) apply_peeling_approximation(H,V);
                apply_R = @(V) apply_peeling_approximation(R,V);
            else
                R = recompress_peeling_general(H,X,AX,tol);
                apply_H = @(V) apply_peeling_approximation_general(H,V);
                apply_R = @(V) apply_peeling_approximation_general(R,V);
            end
            audit_stream = RandStream('mt19937ar','Seed',401);
            X = randn(audit_stream,N,num_test_vectors); AX = problem.matvec(X);
            storage_H = peeling_storage(H); storage_R = peeling_storage(R);
            row = struct('Operator',string(name),'Routine',string(routine),'Tolerance',tol, ...
                'BlockSize',block_size,'AcceptedDepth',H.L_used,'LeafSize',H.leaf_size, ...
                'DirectRanks',string(mat2str([H.levels.rank])), ...
                'RefinedRanks',string(mat2str([R.levels.rank])), ...
                'AuditDirect',sampled_error(AX,apply_H(X)),'AuditRefined',sampled_error(AX,apply_R(X)), ...
                'ExactDirect',exact_error(S,norm_S,apply_H),'ExactRefined',exact_error(S,norm_S,apply_R), ...
                'ForwardColumns',forward,'TransposeColumns',transposed, ...
                'StoragePercentDirect',storage_H.percent,'StoragePercentRefined',storage_R.percent, ...
                'StorageEntriesDirect',storage_H.entries,'StorageEntriesRefined',storage_R.entries, ...
                'StorageMBDirect',storage_H.megabytes,'StorageMBRefined',storage_R.megabytes, ...
                'N',N,'BuildSeconds',build_seconds);
            rows{end+1} = row; %#ok<AGROW>
            fprintf('%-8s tol %.0e  L %d  N_A %4d  (%.0f s)\n',name,tol,H.L_used,forward+transposed,build_seconds);
            fprintf('    w/o  recompression: ranks %-28s exact error %.2e  %5.1f MB\n', ...
                row.DirectRanks,row.ExactDirect,row.StorageMBDirect);
            fprintf('    with recompression: ranks %-28s exact error %.2e  %5.1f MB\n', ...
                row.RefinedRanks,row.ExactRefined,row.StorageMBRefined);
            clear H R apply_H apply_R
        end
    end
    T = struct2table([rows{:}]);
    write_results(T,paths,'table3_schur3d_two_operators.csv');
    comparison = compare_with_reference(T,fullfile(paths.reference,'table3_schur3d_two_operators.csv'), ...
        {'Operator','Routine','Tolerance'}, ...
        {'AcceptedDepth','DirectRanks','RefinedRanks','ForwardColumns','TransposeColumns', ...
         'StorageEntriesDirect','StorageEntriesRefined'}, ...
        {'ExactDirect','ExactRefined','AuditDirect','AuditRefined'});
    result = struct('table',T,'comparison',comparison,'seconds',toc(timer));
    fprintf('table3_schur3d_two_operators: %.0f s\n',result.seconds);

    function Y = counted(X)
        forward = forward+size(X,2);
        Y = problem.matvec(X);
    end
    function Y = counted_transpose(X)
        transposed = transposed+size(X,2);
        Y = problem.matvec_transpose(X);
    end
end
