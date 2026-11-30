function file = write_results(T, paths, name)
%WRITE_RESULTS Write a table to paper/output/<name> and say so.
    file = fullfile(paths.output,name);
    writetable(T,file);
    fprintf('Wrote %s\n',file);
end
