function result = figure6_hessian_randqb(opts)
%FIGURE6_HESSIAN_RANDQB Figure 6: the Hessian test problem, and adaptive
%   peeling against adaptive randQB.
%   Left panel: true source and state of the inverse problem for kappa = 1e-2.
%   Right panel: matvecs against exact error for adaptive randQB applied to
%   the whole 4096-by-4096 Hessian (tolerances 1e-1, ..., 1e-4) and for
%   adaptive peeling (tolerances 1e-1, 1e-3, 1e-6, 1e-9, 1e-12, 1e-14), both
%   with block size 32 and without recompression. The matvecs are counted
%   and include the tests; for randQB they include the products with the
%   transpose, which for this symmetric matrix is the same operation.
%   The peeling rows at 1e-6 and 1e-9 give the ranks [128 64 64 64 64] and
%   [160 96 96 64 64] quoted in Section 4.2.
%
%   Random numbers: rng(101) before every run. opts.output_dir selects
%   another output folder.
%
%   Output in paper/output: figure6_right_randqb_comparison.csv (compared
%   with paper/reference/figure6_right_randqb_comparison.csv) and the
%   figures figure6_left_source_and_state.png and
%   figure6_right_randqb_comparison.eps and .png.
    if nargin < 1, opts = struct(); end
    paths = paper_paths(opts);
    block_size = 32;
    randqb_tolerances  = [1e-1 1e-2 1e-3 1e-4];
    peeling_tolerances = [1e-1 1e-3 1e-6 1e-9 1e-12 1e-14];
    timer = tic;
    problem = paper_problem('hessian'); N = problem.size;

    % Left panel
    left_file = fullfile(paths.output,'figure6_left_source_and_state.png');
    plot_source_and_state(problem,left_file);
    fprintf('Wrote %s\n',left_file);

    % Right panel
    A = dense_matrix(problem.matvec,N); norm_A = norm(A,'fro');
    rows = {}; matvec_count = 0;
    for tol = randqb_tolerances
        matvec_count = 0; rng(101,'twister'); run_timer = tic;
        [ATQ,Q] = adaptive_randqb(@counted,@counted,N,tol,N,block_size);
        err = norm(A-Q*ATQ','fro')/norm_A;
        rows{end+1} = struct('Method',"randQB",'Tolerance',tol,'BlockSize',block_size, ...
            'Rank',size(Q,2),'Depth',NaN,'Ranks',"",'ExactError',err, ...
            'Matvecs',matvec_count,'Seconds',toc(run_timer)); %#ok<AGROW>
        fprintf('randQB   tol %.0e  rank %4d                         exact error %.2e  matvecs %4d\n', ...
            tol,size(Q,2),err,matvec_count);
    end
    for tol = peeling_tolerances
        matvec_count = 0; rng(101,'twister'); run_timer = tic;
        H = adaptive_peeling(@counted,tol,N,block_size);
        ranks = [H.levels.rank];
        err = exact_error(A,norm_A,@(V) apply_peeling_approximation(H,V));
        rows{end+1} = struct('Method',"peeling",'Tolerance',tol,'BlockSize',block_size, ...
            'Rank',sum(ranks),'Depth',H.L_used,'Ranks',string(mat2str(ranks)),'ExactError',err, ...
            'Matvecs',matvec_count,'Seconds',toc(run_timer)); %#ok<AGROW>
        fprintf('peeling  tol %.0e  L %d ranks %-22s exact error %.2e  matvecs %4d\n', ...
            tol,H.L_used,mat2str(ranks),err,matvec_count);
    end
    T = struct2table([rows{:}]);
    write_results(T,paths,'figure6_right_randqb_comparison.csv');
    right_file = fullfile(paths.output,'figure6_right_randqb_comparison');
    plot_comparison(T,right_file);
    fprintf('Wrote %s.eps and .png\n',right_file);
    comparison = compare_with_reference(T,fullfile(paths.reference,'figure6_right_randqb_comparison.csv'), ...
        {'Method','Tolerance'},{'Rank','Ranks','Matvecs'},{'ExactError'});
    result = struct('table',T,'comparison',comparison,'seconds',toc(timer));
    fprintf('figure6_hessian_randqb: %.0f s\n',result.seconds);

    function Y = counted(X)
        matvec_count = matvec_count+size(X,2);
        Y = problem.matvec(X);
    end
end

function plot_comparison(T,file)
% Counted matvecs against exact relative error, both methods.
    q = sortrows(T(T.Method == "randQB",:),'ExactError');
    p = sortrows(T(T.Method == "peeling",:),'ExactError');
    font_size = 26;
    fig = figure('Visible','off','Position',[100 100 640 440]);
    loglog(q.ExactError,q.Matvecs,'-o','LineWidth',2,'MarkerSize',9); hold on; grid on;
    loglog(p.ExactError,p.Matvecs,'-.p','LineWidth',2,'MarkerSize',11);
    set(gca,'TickLabelInterpreter','latex','FontSize',font_size);
    xlabel('Exact relative error','Interpreter','latex','FontSize',font_size+2);
    ylabel('Matvecs','Interpreter','latex','FontSize',font_size+2);
    legend({'Adaptive randQB','Adaptive peeling'},'Interpreter','latex', ...
        'Location','northwest','FontSize',font_size-2);
    print(fig,[file '.eps'],'-depsc');
    print(fig,[file '.png'],'-dpng','-r110');
    close(fig);
end

function plot_source_and_state(problem,file)
% True source m_true and state u_true on the mesh, x to the right and y up.
    n = problem.num_elements+1;
    x = reshape(problem.coords(:,1),n,n); y = reshape(problem.coords(:,2),n,n);
    fields = {reshape(problem.m_true,n,n), reshape(problem.u_true,n,n)};
    maps = {hot(256), jet(256)}; labels = {'$m$','$u$'};
    ticks = {[0 0.25 0.5], [0 0.04 0.08]};
    limits = {0.5, max(problem.u_true)};
    fig = figure('Visible','off','Position',[100 100 1150 420]);
    for k = 1:2
        ax = subplot(1,2,k);
        pcolor(ax,x,y,fields{k}); shading(ax,'interp'); axis(ax,'square');
        set(ax,'XTick',[],'YTick',[],'Box','on');
        colormap(ax,maps{k});
        caxis(ax,[0 limits{k}]);
        bar = colorbar(ax); bar.FontSize = 20; bar.TickLabelInterpreter = 'latex';
        bar.Ticks = ticks{k};
        ylabel(bar,labels{k},'Interpreter','latex','FontSize',30);
    end
    print(fig,file,'-dpng','-r150');
    close(fig);
end
