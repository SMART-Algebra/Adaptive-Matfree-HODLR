function problem = paper_problem(name, n)
%PAPER_PROBLEM A test problem with the settings of the paper.
%   'schur2d'    2D Poisson Schur complement on a 51-by-n grid (second argument n)
%   'schur3d'    3D Poisson Schur complement, 51-by-64-by-64 grid, N = 4096
%   'convdiff3d' 3D convection-diffusion Schur complement, same grid, Pe = 0.5
%   'hessian'    data-misfit Hessian, 64-by-64 nodes, 64-by-64 observations,
%                kappa = 1e-2, reaction 0.5, 1% noise, N = 4096
%   The separators of the 3D problems and the nodes of the Hessian are in
%   kd-tree order with groups of 16.
    switch name
        case 'schur2d'
            problem = create_problem('2d_Schur',struct('nx',51,'ny',n));
        case 'schur3d'
            problem = create_problem('3d_Schur',struct('nx',51,'ny',64,'nz',64,'leaf_size',16));
        case 'convdiff3d'
            problem = create_problem('3d_ConvDiff_Schur', ...
                struct('nx',51,'ny',64,'nz',64,'leaf_size',16,'peclet',0.5));
        case 'hessian'
            problem = create_problem('Hessian',struct('num_elements',63,'num_obs_side',64, ...
                'kappa',1e-2,'reaction',0.5,'noise_level',1e-2,'use_kdtree',true,'leaf_size',16));
        otherwise
            error('paper_problem:name','Unknown problem "%s".',name);
    end
end
