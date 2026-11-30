function root = setup_hodlr
%SETUP_HODLR Add the folders of this repository to the MATLAB path.
%   Run it once per session from any folder: run('<repository>/setup_hodlr.m')
%   or, from the repository root, setup_hodlr. The path is changed for the
%   current session only; nothing is saved or downloaded.
    root = fileparts(mfilename('fullpath'));
    addpath(fullfile(root,'methods'));
    addpath(genpath(fullfile(root,'problems')));
end
