function results = run_all()
%RUN_ALL Run every script of this folder and summarize the comparisons.
%   Each script writes its results to paper/output and prints a comparison
%   with the data of the paper in paper/reference. The whole run takes
%   about 45 minutes on a laptop; see README.md for the time of each script.
%   A script that fails is reported, and the run continues.
    scripts = {'table2_schur2d_scaling','table3_schur3d_two_operators','table4_fixed_rank', ...
        'table5_hessian_block_size','table6_random_samples','figure6_hessian_randqb', ...
        'text_test_widths','text_local_errors'};
    results = struct();
    summary = {};
    for k = 1:numel(scripts)
        fprintf('\n==================== %s ====================\n',scripts{k});
        try
            r = feval(scripts{k});
            results.(scripts{k}) = r;
            names = fieldnames(r);
            for j = 1:numel(names)
                if startsWith(names{j},'comparison')
                    c = r.(names{j});
                    summary{end+1} = sprintf('%-30s %-40s %3d/%-3d rows, %d exact disagreement(s), errors within %.1e', ...
                        scripts{k},c.file,c.matched,c.rows,c.exact_mismatches,c.max_relative_difference); %#ok<AGROW>
                end
            end
            summary{end} = sprintf('%s  (%.0f s)',summary{end},r.seconds);
        catch err
            summary{end+1} = sprintf('%-30s FAILED: %s',scripts{k},err.message); %#ok<AGROW>
            fprintf('%s\n',getReport(err,'basic'));
        end
        close all force
    end
    fprintf('\n==================== summary ====================\n');
    fprintf('%s\n',summary{:});
end
