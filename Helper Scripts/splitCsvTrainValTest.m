function outFiles = splitCsvTrainValTest(csvPath)
%SPLITCSVTRAINVALTEST Split one CSV into training / validation / testing files.
%   splitCsvTrainValTest("Cam_Walk_1.csv") writes, in the same folder:
%       Cam_Walk_1training.csv    first 70% of the data rows
%       Cam_Walk_1validation.csv  next 15%
%       Cam_Walk_1testing.csv     last 15%
%   Each file keeps the original header line, and every data row is copied
%   exactly as text (no reformatting of numbers). The rows stay in their
%   original time order.
%
%   splitCsvTrainValTest() with no input opens a file picker.
%   Returns the three output paths.

    % ---- pick the file if none was given --------------------------------
    if nargin < 1 || strlength(string(csvPath)) == 0
        [f, p] = uigetfile("*.csv", "Choose a CSV file to split");
        if isequal(f, 0)
            disp("No file chosen.");
            outFiles = strings(0);
            return
        end
        csvPath = fullfile(p, f);
    end
    csvPath = string(csvPath);
    if ~isfile(csvPath)
        error("File not found: %s", csvPath);
    end

    % ---- read the file as lines of text ---------------------------------
    txt = fileread(csvPath);
    lines = splitlines(string(txt));       % handles \n and \r\n
    lines = lines(strlength(strtrim(lines)) > 0);   % drop blank lines
    if numel(lines) < 2
        error("%s has no data rows.", csvPath);
    end
    header = lines(1);
    data   = lines(2:end);
    N = numel(data);

    % ---- 70 / 15 / 15 split by row order --------------------------------
    nTrain = round(0.70 * N);
    nVal   = round(0.15 * N);
    nTest  = N - nTrain - nVal;            % the rest, so no row is lost
    parts = {data(1:nTrain), ...
             data(nTrain + 1:nTrain + nVal), ...
             data(nTrain + nVal + 1:end)};
    suffixes = ["training", "validation", "testing"];

    % ---- write the three files next to the original ---------------------
    [folder, name] = fileparts(csvPath);
    outFiles = strings(1, 3);
    for k = 1:3
        outFiles(k) = fullfile(folder, name + suffixes(k) + ".csv");
        fid = fopen(outFiles(k), "w");
        if fid < 0
            error("Could not write %s", outFiles(k));
        end
        fprintf(fid, "%s\n", header);
        if ~isempty(parts{k})
            fprintf(fid, "%s\n", parts{k});
        end
        fclose(fid);
    end

    fprintf("%s: %d data rows -> %d training, %d validation, %d testing\n", ...
        name + ".csv", N, nTrain, nVal, nTest);
    fprintf("  %s\n", outFiles);
end
