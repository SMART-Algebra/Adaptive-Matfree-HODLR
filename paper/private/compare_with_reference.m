function c = compare_with_reference(T, reference_file, keys, exact, approx)
%COMPARE_WITH_REFERENCE Compare a result table with the data of the paper.
%   c = COMPARE_WITH_REFERENCE(T, reference_file, keys, exact, approx)
%   matches the rows of the table T with the rows of the CSV file by the
%   columns in `keys`, and prints a short comparison:
%     exact   columns that must agree exactly (depths, rank lists, matvec
%             counts); every disagreement is listed
%     approx  numeric columns (errors); the largest relative difference
%             |new - reference| / |reference| is reported per column
%   With the fixed seeds of the scripts, the exact columns are expected to
%   agree on any machine. The errors can differ in the last digits, because
%   they depend on the rounding of the linear algebra libraries.
%
%   Output fields: file, rows (rows of T), matched, exact_mismatches,
%   max_relative_difference (over all approx columns).
    R = readtable(reference_file,'TextType','string','Delimiter',',');
    [~,name,ext] = fileparts(reference_file);
    c = struct('file',[name ext],'rows',height(T),'matched',0, ...
        'exact_mismatches',0,'max_relative_difference',0);
    worst = zeros(1,numel(approx));
    messages = {};
    for i = 1:height(T)
        hit = true(height(R),1);
        for k = 1:numel(keys)
            hit = hit & same_values(R.(keys{k}),T.(keys{k})(i));
        end
        j = find(hit);
        if numel(j) ~= 1
            messages{end+1} = sprintf('    row %d of the new results has %d matching reference rows', ...
                i,numel(j)); %#ok<AGROW>
            continue;
        end
        c.matched = c.matched+1;
        for k = 1:numel(exact)
            a = T.(exact{k})(i); b = R.(exact{k})(j);
            if ~same_exact(a,b)
                c.exact_mismatches = c.exact_mismatches+1;
                messages{end+1} = sprintf('    %s differs in row %d (%s): new %s, reference %s', ...
                    exact{k},i,describe(T(i,keys)),show(a),show(b)); %#ok<AGROW>
            end
        end
        for k = 1:numel(approx)
            a = double(T.(approx{k})(i)); b = double(R.(approx{k})(j));
            if isnan(a) && isnan(b), continue; end
            if b == 0, d = abs(a); else, d = abs(a-b)/abs(b); end
            worst(k) = max(worst(k),d);
        end
    end
    c.max_relative_difference = max([worst,0]);
    fprintf('Comparison with reference/%s: %d of %d rows matched\n',c.file,c.matched,c.rows);
    if c.exact_mismatches == 0 && c.matched == c.rows
        fprintf('  %s: identical in all rows\n',strjoin(exact,', '));
    else
        fprintf('  %s: %d disagreement(s)\n',strjoin(exact,', '),c.exact_mismatches);
    end
    for k = 1:numel(messages), fprintf('%s\n',messages{k}); end
    for k = 1:numel(approx)
        fprintf('  %s: largest relative difference %.1e\n',approx{k},worst(k));
    end
end

function tf = same_values(column,value)
% Rows of a reference column that equal one key value.
    if isnumeric(column) || islogical(column)
        value = double(value); column = double(column);
        tf = abs(column-value) <= 1e-12*abs(value);
    else
        tf = strtrim(string(column)) == strtrim(string(value));
    end
end

function tf = same_exact(a,b)
% Equal numbers, or equal lists of ranks written as '[r1 r2 ...]'.
    if (isnumeric(a) || islogical(a)) && (isnumeric(b) || islogical(b))
        tf = isequaln(double(a),double(b));
        return;
    end
    a = string(a); b = string(b);
    if ismissing(a), a = ""; end
    if ismissing(b), b = ""; end
    if startsWith(strtrim(a),"[") || startsWith(strtrim(b),"[") || ...
            ~isnan(str2double(a)) || ~isnan(str2double(b))
        tf = isequal(str2num(char(a)),str2num(char(b))); %#ok<ST2NM>
    else
        tf = strtrim(a) == strtrim(b);
    end
end

function text = show(value)
    if isnumeric(value) || islogical(value), text = mat2str(double(value)); else, text = char(string(value)); end
end

function text = describe(row)
    names = row.Properties.VariableNames;
    parts = cell(1,numel(names));
    for k = 1:numel(names)
        parts{k} = sprintf('%s=%s',names{k},show(row.(names{k})));
    end
    text = strjoin(parts,', ');
end
