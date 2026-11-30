function paths = paper_paths(opts)
%PAPER_PATHS Add the library to the path and return the folders of the paper scripts.
%   paths.root      repository root
%   paths.output    folder for the results, created if needed: paper/output,
%                   or opts.output_dir if the options of the script have it
%   paths.reference paper/reference, the data of the runs reported in the paper
    paper_dir = fileparts(fileparts(mfilename('fullpath')));
    paths.root = fileparts(paper_dir);
    paths.output = fullfile(paper_dir,'output');
    paths.reference = fullfile(paper_dir,'reference');
    if nargin >= 1 && isfield(opts,'output_dir') && ~isempty(opts.output_dir)
        paths.output = char(opts.output_dir);
    end
    addpath(fullfile(paths.root,'methods'));
    addpath(genpath(fullfile(paths.root,'problems')));
    if ~isfolder(paths.output), mkdir(paths.output); end
end
