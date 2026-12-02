%% ML.m  Person identification from 6-axis IMU logs, with ONE MODEL SET PER
%        ACTIVITY (Speed, Walk, Sat) and a confidence score for every
%        prediction. Six model types are compared:
%
%     CNN     1-D convolutional network on the raw world-frame signal
%     GMM     one Gaussian mixture per person on hand-crafted window features
%     KNN     k-nearest neighbours on the same hand-crafted features
%             CNN, GMM and KNN use only the best setting per activity from
%             earlier searches (cfg.cnnBest / gmmBest / knnBest). Set
%             cfg.cnnSearch / gmmSearch / knnSearch = true to search again.
%     AR      one autoregressive model per person; a window is assigned to
%             the person whose AR model predicts it best (likelihood of the
%             prediction errors). 'ar' = each channel on its own,
%             'var' = all 6 channels predict each other (vector AR).
%     AR-GMM  GMM on hand-crafted features + per-window AR coefficients
%     AR-KNN  KNN on hand-crafted features + per-window AR coefficients
%             (cfg.arFeatureSet = 'ar' uses the AR coefficients alone)
%             The three AR models are OFF by default: set cfg.runAR /
%             cfg.runARFeatures = true to include them.
%
% Pipeline
%   1) Preprocess every CSV into the world frame (same idea as plot_imu.m):
%        Mahony orientation -> rotate accel AND gyro into the world frame
%        -> remove gravity -> rotate horizontal axes to the walking heading.
%        Result per sample: [aFwd aLat aZ wFwd wLat wZ].
%   2) Resample all files to one common rate.
%   3) For EACH activity: split every file 70/15/15 in time into
%      Training / Validation / Testing BEFORE windowing, cut windows,
%      try every setting in the Settings section on the validation set,
%      keep the best per model type (highest val macro-F1, ties -> lowest
%      val log-loss), then evaluate the winners ONCE on the test set.
%   4) Print a summary and save the winning models to person_models.mat.
%
% File names must look like  <Subject>_<Activity>_<n>.csv
%
% Requires: Deep Learning Toolbox (CNN), Statistics and Machine Learning
% Toolbox (fitgmdist, pca, fitcknn).

clear; clc; close all; rng(0);

%% ---------------------------- Settings ----------------------------------
cfg.dataDir     = pwd;           % folder holding the CSVs
cfg.pattern     = '*_*_*.csv';
cfg.activities  = {'Speed', 'Walk', 'Sat'};   % one model set is trained per entry
cfg.winSec      = 2.0;           % window length (s)
cfg.hopSec      = 1.0;           % hop between windows (s) -> 50 % overlap
cfg.fractions   = [0.70 0.15 0.15];   % train / val / test share of EVERY file
cfg.showTop     = 8;             % how many search results to print per model
cfg.saveFile    = 'person_models.mat';

% ---- CNN ----
% Layer layouts. filters(b) = filters in conv block b, kernels(b) = kernel
% length; a 2x max-pool follows every block except the last.
cfg.cnnArchs = struct( ...
    'name',    {'small-2', 'base-3',   'wide-3',     'deep-4',         'longKernel-3'}, ...
    'filters', {[16 32],   [32 64 64], [64 128 128], [32 64 64 128],   [32 64 64]}, ...
    'kernels', {[7 5],     [7 5 3],    [7 5 3],      [7 5 5 3],        [15 9 5]});
cfg.cnnSearch = false;           % false = train only cfg.cnnBest below
                                 % true  = try every layout x cnnLR x cnnDropout
cfg.cnnBest.Speed = struct('arch', 'base-3', 'lr', 3e-4, 'dropout', 0.5);   % winners of the
cfg.cnnBest.Walk  = struct('arch', 'deep-4', 'lr', 1e-3, 'dropout', 0.5);   % last full search
cfg.cnnBest.Sat   = struct('arch', 'wide-3', 'lr', 1e-3, 'dropout', 0.5);
cfg.cnnLR        = [1e-3 3e-4];  % used only when cnnSearch = true
cfg.cnnDropout   = [0.3 0.5];    % used only when cnnSearch = true
cfg.cnnEpochs    = 40;
cfg.batchSize    = 32;
cfg.showTraining = false;        % true = training-progress window per CNN

% ---- GMM ----
cfg.gmmSearch = false;           % false = standard GMM uses only cfg.gmmBest below
                                 % true  = standard GMM searches the grid too
cfg.gmmBest.Speed = struct('K', 2, 'cov', 'full', 'reg', 1e-1);   % winners of the
cfg.gmmBest.Walk  = struct('K', 4, 'cov', 'full', 'reg', 1e-2);   % last full search
cfg.gmmBest.Sat   = struct('K', 2, 'cov', 'full', 'reg', 1e-1);
% Grid - always used by AR-GMM, and by GMM when gmmSearch = true
cfg.gmmK   = 1:4;                    % Gaussian components per person
cfg.gmmCov = {'diagonal', 'full'};
cfg.gmmReg = [1e-3 1e-2 1e-1];       % added to covariance diagonals

% ---- KNN ----
cfg.knnSearch = false;           % false = standard KNN uses only cfg.knnBest below
cfg.knnBest.Speed = struct('k', 5, 'dist', 'cityblock', 'weight', 'equal',          'space', 'zscore');
cfg.knnBest.Walk  = struct('k', 3, 'dist', 'cityblock', 'weight', 'squaredinverse', 'space', 'zscore');
cfg.knnBest.Sat   = struct('k', 3, 'dist', 'cityblock', 'weight', 'equal',          'space', 'zscore');
% Grid - always used by AR-KNN, and by KNN when knnSearch = true
cfg.knnK      = [1 3 5 7 9 15];
cfg.knnDist   = {'euclidean', 'cityblock', 'cosine'};
cfg.knnWeight = {'equal', 'inverse', 'squaredinverse'};
cfg.knnSpace  = {'zscore', 'pca'};   % all z-scored features, or the PCA projection

% ---- Which AR models to run ----
cfg.runAR         = false;           % AR classifier
cfg.runARFeatures = false;           % AR-GMM and AR-KNN

% ---- AR classifier search ----
% Signals are low-passed and downsampled first: at 200 Hz one step spans
% ~100 samples, so a low-order AR model would only describe sensor noise.
cfg.arFs     = [25 50];              % rate (Hz) the AR models work at
cfg.arOrders = [2 4 6 8 12];         % number of past samples used (order p)
cfg.arTypes  = {'ar', 'var'};        % independent channels / vector AR

% ---- AR features for AR-GMM / AR-KNN ----
cfg.arFeatFs     = [25 50];
cfg.arFeatOrders = [4 8];
cfg.arFeatureSet = 'standard+ar';    % 'standard+ar' or 'ar' (AR coefficients only)

%% ------------------ 1) Load + preprocess to world frame -----------------
files = dir(fullfile(cfg.dataDir, cfg.pattern));
if isempty(files)
    error('No CSV files matching %s in %s', cfg.pattern, cfg.dataDir);
end

rec = struct('name', {}, 'subject', {}, 'activity', {}, 't', {}, 'X', {}, 'fs', {});
rawSeen = {};
for i = 1:numel(files)
    fn = fullfile(files(i).folder, files(i).name);
    [~, name] = fileparts(fn);
    parts = split(name, '_');

    M = readmatrix(fn, 'FileType', 'text', 'Delimiter', ',');
    if size(M, 2) < 7
        warning('%s: fewer than 7 columns, skipped.', files(i).name);
        continue
    end
    M = M(:, 1:7);                       % time, acc xyz (g), gyro xyz (deg/s)
    M = M(all(isfinite(M), 2), :);
    [~, ia] = unique(M(:, 1));           % drop repeated timestamps
    M = M(ia, :);

    % Skip exact duplicate recordings (e.g. a file saved twice)
    isDup = false;
    for j = 1:numel(rawSeen)
        if isequal(size(rawSeen{j}), size(M)) && isequal(rawSeen{j}, M)
            isDup = true; break
        end
    end
    if isDup
        warning('%s is identical to an earlier file, skipped.', files(i).name);
        continue
    end
    rawSeen{end+1} = M; %#ok<SAGROW>

    t   = (M(:, 1) - M(1, 1)) / 1e6;
    fs  = 1 / median(diff(t));
    acc = M(:, 2:4);
    gyr = M(:, 5:7);

    % Normalise the activity name to the spelling used in cfg.activities
    act = parts{2};
    hit = find(strcmpi(cfg.activities, act), 1);
    if ~isempty(hit), act = cfg.activities{hit}; end

    r.name     = name;
    r.subject  = parts{1};
    r.activity = act;
    r.t        = t;
    r.X        = imuToWorld(t, acc, gyr, fs);   % N x 6, world/heading frame
    r.fs       = fs;
    rec(end+1) = r; %#ok<SAGROW>
    fprintf('Loaded %-16s  %-6s %-6s  %6d samples  %.0f Hz  %.1f s\n', ...
            name, r.subject, r.activity, numel(t), fs, t(end));
end

% Resample everything onto one uniform time grid
fsT = round(median([rec.fs]));
for i = 1:numel(rec)
    tu = (0:1/fsT:rec(i).t(end))';
    rec(i).X = interp1(rec(i).t, rec(i).X, tu, 'linear', 'extrap');
    rec(i).t = tu;
end
W = round(cfg.winSec * fsT);
H = round(cfg.hopSec * fsT);
fprintf('\nCommon rate %d Hz, window %d samples (%.1f s), hop %d samples\n', fsT, W, cfg.winSec, H);

other = setdiff(unique({rec.activity}), cfg.activities);
if ~isempty(other)
    fprintf('Ignoring activities not in cfg.activities: %s\n', strjoin(other, ', '));
end

nGmm = numel(cfg.gmmK) * numel(cfg.gmmCov) * numel(cfg.gmmReg);
nKnn = numel(cfg.knnK) * numel(cfg.knnDist) * numel(cfg.knnWeight) * numel(cfg.knnSpace);
nAr  = numel(cfg.arFs) * numel(cfg.arOrders) * numel(cfg.arTypes);
nArF = numel(cfg.arFeatFs) * numel(cfg.arFeatOrders);
fprintf('Settings tried per activity: CNN %s, GMM %s, KNN %s, AR %s, AR-GMM %s, AR-KNN %s\n', ...
        ternary(cfg.cnnSearch, 'full search', 'best only'), ...
        ternary(cfg.gmmSearch, num2str(nGmm), 'best only'), ...
        ternary(cfg.knnSearch, num2str(nKnn), 'best only'), ...
        ternary(cfg.runAR, num2str(nAr), 'off'), ...
        ternary(cfg.runARFeatures, num2str(nArF*nGmm), 'off'), ...
        ternary(cfg.runARFeatures, num2str(nArF*nKnn), 'off'));

%% --------------- 2-3) Train + test one model set per activity -----------
summaryRows = [];
models = struct();
for a = 1:numel(cfg.activities)
    act = cfg.activities{a};
    sel = strcmp({rec.activity}, act);
    if ~any(sel)
        warning('No recordings for activity "%s" - skipped.', act);
        continue
    end
    [row, model] = runActivity(rec(sel), act, fsT, W, H, cfg);
    if isempty(row), continue, end
    summaryRows = [summaryRows; row]; %#ok<AGROW>
    models.(act) = model;
end

%% ------------------------------ Summary ---------------------------------
if isempty(summaryRows)
    error('No activity had enough data to train a model.');
end
keys = {'CNN', 'GMM', 'KNN'};
if cfg.runAR,         keys = [keys {'AR'}];               end
if cfg.runARFeatures, keys = [keys {'AR_GMM', 'AR_KNN'}]; end
S = struct2table(summaryRows);
fprintf('\n#################### SUMMARY: one model set per activity ####################\n');
fprintf('Per-window TEST accuracy (%%):\n');
disp(S(:, [{'Activity', 'TestWindows'}, strcat(keys, '_Acc_pct')]))
fprintf('Recordings whose averaged test-window probabilities pick the correct person:\n');
disp(S(:, [{'Activity'}, strcat(keys, '_RecRight')]))
fprintf('Settings chosen on the validation set:\n');
for r = 1:height(S)
    for k = 1:numel(keys)
        fprintf('  %-6s %-7s %s\n', S.Activity(r), strrep(keys{k}, '_', '-'), S.([keys{k} '_Config'])(r));
    end
end

save(cfg.saveFile, 'models', 'cfg', 'fsT', 'W', 'H');
fprintf('\nSaved %d activity model sets to %s\n', numel(fieldnames(models)), cfg.saveFile);


%% ========================================================================
%                              LOCAL FUNCTIONS
%  ========================================================================

function [row, model] = runActivity(rec, act, fsT, W, H, cfg)
% Split, window, search + train all six model types, and report results
% for ONE activity.
    row = [];  model = [];
    splits  = {'train', 'val', 'test'};
    classes = unique({rec.subject});
    nC      = numel(classes);

    fprintf('\n==================== %s : %d recordings | people: %s ====================\n', ...
            upper(act), numel(rec), strjoin(classes, ', '));
    if nC < 2
        warning('%s: only one person (%s), nothing to tell apart - skipped.', act, classes{1});
        return
    end

    % ---- Split into Train / Val / Test, then window ----
    for s = 1:3
        D.(splits{s}).X = {};
        D.(splits{s}).y = {};
        D.(splits{s}).f = zeros(0, 1);      % which recording each window came from
    end
    for i = 1:numel(rec)
        N = size(rec(i).X, 1);
        e = round(cumsum([0 cfg.fractions]) * N);
        idx = {e(1)+1:e(2), e(2)+1:e(3), e(3)+1:N};
        for s = 1:3
            seg = rec(i).X(idx{s}, :);
            for k = 1:H:(size(seg, 1) - W + 1)
                D.(splits{s}).X{end+1, 1} = seg(k:k+W-1, :)';   % 6 x W
                D.(splits{s}).y{end+1, 1} = rec(i).subject;
                D.(splits{s}).f(end+1, 1) = i;
            end
        end
    end
    for s = 1:3
        D.(splits{s}).Y = categorical(D.(splits{s}).y, classes);
    end
    if any(countcats(D.train.Y) == 0) || isempty(D.val.Y) || isempty(D.test.Y)
        warning('%s: a person has no training windows, or val/test is empty - skipped.', act);
        return
    end
    YTr = D.train.Y;  YVa = D.val.Y;  YTe = D.test.Y;

    fprintf('Windows per split:\n');
    disp(table(categorical(classes(:)), countcats(YTr), countcats(YVa), ...
               countcats(YTe), 'VariableNames', {'Person', 'Train', 'Val', 'Test'}))

    % Per-channel z-score using training statistics only (CNN + AR classifier)
    allTr = cat(2, D.train.X{:});
    chMu  = mean(allTr, 2);
    chSd  = std(allTr, 0, 2);   chSd(chSd == 0) = 1;
    normC = @(Xc) cellfun(@(x) (x - chMu) ./ chSd, Xc, 'UniformOutput', false);
    XTr = normC(D.train.X);   XVa = normC(D.val.X);   XTe = normC(D.test.X);

    % =============================== CNN =================================
    [bestCNN, cnnRows] = runCNN(XTr, YTr, XVa, YVa, classes, W, cfg, act);
    if numel(cnnRows) > 1, printSearch(cnnRows, sprintf('%s CNN', act), cfg.showTop); end

    % ===================== Standard GMM + KNN ============================
    FTr = windowFeatures(D.train.X, fsT);
    FVa = windowFeatures(D.val.X,   fsT);
    FTe = windowFeatures(D.test.X,  fsT);
    SF  = prepFeatures(FTr, FVa, FTe);
    fprintf('[%s] Standard features: %d raw -> %d PCA components\n', act, SF.nRaw, SF.nPC);
    meta = rmfield(SF, {'zscore', 'pca'});

    gGrid = gmmGrid(cfg, act, ~cfg.gmmSearch);
    kGrid = knnGrid(cfg, act, ~cfg.knnSearch);
    [bestGMM, gmmRows] = searchGMM(SF.pca, YTr, YVa, classes, gGrid, '', [], emptyRows(), meta);
    printSearch(gmmRows, sprintf('%s GMM', act), cfg.showTop);
    [bestKNN, knnRows] = searchKNN(SF, YTr, YVa, classes, kGrid, '', [], emptyRows(), meta);
    printSearch(knnRows, sprintf('%s KNN', act), cfg.showTop);

    % ========================= AR classifier =============================
    bestAR = [];  arRows = emptyRows();
    if cfg.runAR
        fprintf('[%s] AR classifier search...\n', act);
        [bestAR, arRows] = searchARClassifier(XTr, YTr, XVa, YVa, classes, cfg, fsT);
        printSearch(arRows, sprintf('%s AR', act), cfg.showTop);
    end

    % ===================== AR-feature GMM + KNN ==========================
    bestARGMM = [];  argmmRows = emptyRows();
    bestARKNN = [];  arknnRows = emptyRows();
    gGridFull = gmmGrid(cfg, act, false);    % AR versions always search the full grid
    kGridFull = knnGrid(cfg, act, false);
    if ~cfg.runARFeatures, arFeatFs = []; else, arFeatFs = cfg.arFeatFs; end
    for fsA = arFeatFs
        f = max(1, round(fsT / fsA));
        for p = cfg.arFeatOrders
            if p >= floor(W / f) - 2, continue, end
            prefix = sprintf('AR(%d)@%gHz | ', p, fsT / f);
            A = cellfun(@(Xc) arFeatures(downsampleWin(Xc, f), p), ...
                        {D.train.X, D.val.X, D.test.X}, 'UniformOutput', false);
            if strcmpi(cfg.arFeatureSet, 'ar')
                Fs = A;
            else
                Fs = {[FTr A{1}], [FVa A{2}], [FTe A{3}]};
            end
            SA = prepFeatures(Fs{:});
            fprintf('[%s] %s features: %d raw -> %d PCA components\n', ...
                    act, strtrim(prefix(1:end-2)), SA.nRaw, SA.nPC);
            meta = rmfield(SA, {'zscore', 'pca'});
            meta.arOrder = p;  meta.downsample = f;  meta.featureSet = cfg.arFeatureSet;
            [bestARGMM, argmmRows] = searchGMM(SA.pca, YTr, YVa, classes, gGridFull, prefix, bestARGMM, argmmRows, meta);
            [bestARKNN, arknnRows] = searchKNN(SA,     YTr, YVa, classes, kGridFull, prefix, bestARKNN, arknnRows, meta);
        end
    end
    if cfg.runARFeatures
        printSearch(argmmRows, sprintf('%s AR-GMM', act), cfg.showTop);
        printSearch(arknnRows, sprintf('%s AR-KNN', act), cfg.showTop);
    end

    % ================== Test the winners (once each) =====================
    names = strings(0, 1);  labels = strings(0, 1);  Ps = {};
    if ~isempty(bestCNN)
        [~, P] = classify(bestCNN.net, XTe, 'MiniBatchSize', 64);
        names(end+1, 1) = "CNN";  labels(end+1, 1) = bestCNN.label;  Ps{end+1} = P(:, bestCNN.order);
    end
    if ~isempty(bestGMM)
        names(end+1, 1) = "GMM";  labels(end+1, 1) = bestGMM.label;
        Ps{end+1} = gmmPosterior(bestGMM.models, bestGMM.test, bestGMM.logPrior);
    end
    if ~isempty(bestKNN)
        names(end+1, 1) = "KNN";  labels(end+1, 1) = bestKNN.label;
        Ps{end+1} = knnProbs(bestKNN.mdl, bestKNN.test, classes);
    end
    if ~isempty(bestAR)
        LL = arLogLik(bestAR.mdl, downsampleWin(XTe, bestAR.mdl.f));
        names(end+1, 1) = "AR";  labels(end+1, 1) = bestAR.label;
        Ps{end+1} = arPosterior(LL, bestAR.beta);
    end
    if ~isempty(bestARGMM)
        names(end+1, 1) = "AR-GMM";  labels(end+1, 1) = bestARGMM.label;
        Ps{end+1} = gmmPosterior(bestARGMM.models, bestARGMM.test, bestARGMM.logPrior);
    end
    if ~isempty(bestARKNN)
        names(end+1, 1) = "AR-KNN";  labels(end+1, 1) = bestARKNN.label;
        Ps{end+1} = knnProbs(bestARKNN.mdl, bestARKNN.test, classes);
    end
    nM = numel(names);
    if nM == 0
        warning('%s: no model could be trained - skipped.', act);
        return
    end

    yPred = cell(1, nM);  mList = cell(1, nM);  cList = cell(1, nM);  Trec = cell(1, nM);
    for j = 1:nM
        yPred{j} = probsToLabels(Ps{j}, classes);
        mList{j} = evalMetrics(YTe, yPred{j}, classes);
        cList{j} = confidenceStats(YTe, Ps{j}, classes);
        Trec{j}  = recordingTable(D.test.f, Ps{j}, rec, classes);
    end
    mAll = [mList{:}];   cAll = [cList{:}];

    fprintf('\n----------- %s TEST RESULTS (%d test windows) -----------\n', upper(act), numel(YTe));
    disp(table(names, labels, ...
         round(100*[mAll.acc]', 1), ...
         round(100*[mAll.macroF1]', 1), ...
         round(100*[cAll.meanConf]', 1), ...
         round(100*[cAll.confCorrect]', 1), ...
         round(100*[cAll.confWrong]', 1), ...
         round(100*[cAll.pTrue]', 1), ...
         round([cAll.logLoss]', 3), ...
         'VariableNames', {'Model', 'Settings', 'Accuracy_pct', 'MacroF1_pct', 'MeanConf_pct', ...
                           'ConfWhenRight_pct', 'ConfWhenWrong_pct', 'ProbOnTruePerson_pct', 'LogLoss'}))

    for j = 1:nM
        fprintf('%s %s per person:\n', act, names(j));  disp(perClassTable(mAll(j), classes))
    end
    for j = 1:nM
        fprintf('%s %s - who is in each recording (test windows only):\n', act, names(j));
        disp(Trec{j})
    end

    % Figures: confusion matrices (top) + confidence distributions (bottom)
    fig = figure('Name', sprintf('Person ID - %s - test set', act), 'NumberTitle', 'off', ...
                 'Color', 'w', 'Position', [40 60 min(330*nM, 1900) 720]);
    tl  = tiledlayout(fig, 2, nM, 'TileSpacing', 'compact');
    title(tl, sprintf('Person identification - %s - test set', act))
    for j = 1:nM
        nexttile(tl, j);
        confusionchart(YTe, yPred{j}, 'Title', sprintf('%s  (acc %.1f %%)', names(j), 100*mAll(j).acc), ...
            'RowSummary', 'row-normalized');
        plotConfidence(nexttile(tl, nM + j), cAll(j), nC, sprintf('%s confidence', names(j)));
    end

    % ---- Summary row for this activity ----
    row.Activity    = string(act);
    row.Recordings  = numel(rec);
    row.People      = nC;
    row.TestWindows = numel(YTe);
    for mName = ["CNN", "GMM", "KNN", "AR", "AR-GMM", "AR-KNN"]
        key = strrep(mName, "-", "_");
        j = find(names == mName, 1);
        if isempty(j)
            row.(key + "_Acc_pct")  = NaN;
            row.(key + "_RecRight") = "n/a";
            row.(key + "_Config")   = "n/a";
        else
            T = Trec{j};
            row.(key + "_Acc_pct")  = round(100*mAll(j).acc, 1);
            row.(key + "_RecRight") = sprintf("%d/%d", nnz(T.TruePerson == T.Predicted), height(T));
            row.(key + "_Config")   = labels(j);
        end
    end

    % ---- Everything needed to classify new windows of this activity ----
    model.activity = act;
    model.classes  = classes;
    model.channelNorm = struct('chMu', chMu, 'chSd', chSd);   % used by CNN + AR
    model.cnn   = packModel(bestCNN,   cnnRows);
    model.gmm   = packModel(bestGMM,   gmmRows);
    model.knn   = packModel(bestKNN,   knnRows);
    model.ar    = packModel(bestAR,    arRows);
    model.argmm = packModel(bestARGMM, argmmRows);
    model.arknn = packModel(bestARKNN, arknnRows);
end

% =========================================================================
%   CNN
% =========================================================================
function [best, rows] = runCNN(XTr, YTr, XVa, YVa, classes, W, cfg, act)
    nC  = numel(classes);
    nCh = size(XTr{1}, 1);
    cnt  = countcats(YTr);                   % weights so no person dominates
    clsW = numel(YTr) ./ (nC * cnt);
    if cfg.showTraining, plotOpt = 'training-progress'; else, plotOpt = 'none'; end

    % Which settings to train
    list = struct('arch', {}, 'lr', {}, 'dropout', {});
    if ~cfg.cnnSearch && isfield(cfg.cnnBest, act)
        b  = cfg.cnnBest.(act);
        ai = find(strcmp({cfg.cnnArchs.name}, b.arch), 1);
        if isempty(ai), error('cfg.cnnBest.%s.arch "%s" is not in cfg.cnnArchs', act, b.arch); end
        list(1) = struct('arch', cfg.cnnArchs(ai), 'lr', b.lr, 'dropout', b.dropout);
    else
        for ai = 1:numel(cfg.cnnArchs)
            for lr = cfg.cnnLR
                for dp = cfg.cnnDropout
                    list(end+1) = struct('arch', cfg.cnnArchs(ai), 'lr', lr, 'dropout', dp); %#ok<AGROW>
                end
            end
        end
    end

    fprintf('[%s] CNN: %d setting(s) on %d training windows\n', act, numel(list), numel(XTr));
    rows = emptyRows();  best = [];
    for n = 1:numel(list)
        L = list(n);
        label = sprintf('%s lr=%.0e drop=%.1f', L.arch.name, L.lr, L.dropout);
        layers = buildCNN(nCh, W, nC, L.arch, L.dropout, classes, clsW);
        opts = trainingOptions('adam', ...
            'MaxEpochs',           cfg.cnnEpochs, ...
            'MiniBatchSize',       cfg.batchSize, ...
            'InitialLearnRate',    L.lr, ...
            'L2Regularization',    1e-4, ...
            'Shuffle',             'every-epoch', ...
            'ValidationData',      {XVa, YVa}, ...
            'ValidationFrequency', max(1, floor(numel(XTr) / cfg.batchSize)), ...
            'ValidationPatience',  8, ...
            'OutputNetwork',       'best-validation-loss', ...
            'Plots',               plotOpt, ...
            'Verbose',             false);
        rng(0);  tic
        try
            net = trainNetwork(XTr, YTr, layers, opts);
        catch err
            fprintf('  [%2d/%d] %-32s : training failed (%s)\n', n, numel(list), label, err.message);
            continue
        end
        [~, ord] = ismember(classes, cellstr(net.Layers(end).Classes));
        [~, P] = classify(net, XVa, 'MiniBatchSize', 64);
        sc = valScore(YVa, P(:, ord), classes);
        fprintf('  [%2d/%d] %-32s : val acc %5.1f %%, F1 %5.1f %%, log-loss %.3f  (%.0f s)\n', ...
                n, numel(list), label, 100*sc.acc, 100*sc.macroF1, sc.logLoss, toc);
        rows(end+1) = makeRow(label, sc); %#ok<AGROW>
        if isBetter(sc, best)
            best = struct('acc', sc.acc, 'macroF1', sc.macroF1, 'logLoss', sc.logLoss, ...
                          'label', label, 'net', net, 'order', ord, ...
                          'arch', L.arch, 'lr', L.lr, 'dropout', L.dropout);
        end
    end
end

function layers = buildCNN(nCh, W, nC, arch, dropout, classes, clsW)
% conv -> batchnorm -> relu blocks (2x max-pool between blocks),
% then global average pooling, dropout and a softmax output.
    layers = sequenceInputLayer(nCh, 'MinLength', W, 'Normalization', 'none');
    nB = numel(arch.filters);
    for b = 1:nB
        layers = [layers
                  convolution1dLayer(arch.kernels(b), arch.filters(b), 'Padding', 'same')
                  batchNormalizationLayer
                  reluLayer]; %#ok<AGROW>
        if b < nB
            layers = [layers; maxPooling1dLayer(2, 'Stride', 2)]; %#ok<AGROW>
        end
    end
    layers = [layers
              globalAveragePooling1dLayer
              dropoutLayer(dropout)
              fullyConnectedLayer(nC)
              softmaxLayer
              classificationLayer('Classes', classes, 'ClassWeights', clsW)];
end

% =========================================================================
%   GMM / KNN searches (shared by the standard and AR-feature versions)
% =========================================================================
function g = gmmGrid(cfg, act, useBest)
% Settings for a GMM search: the single best setting for this activity
% (if requested and available) or the full grid.
    if useBest && isfield(cfg.gmmBest, act)
        b = cfg.gmmBest.(act);
        g = struct('K', b.K, 'cov', {{b.cov}}, 'reg', b.reg);
    else
        g = struct('K', cfg.gmmK, 'cov', {cfg.gmmCov}, 'reg', cfg.gmmReg);
    end
end

function g = knnGrid(cfg, act, useBest)
    if useBest && isfield(cfg.knnBest, act)
        b = cfg.knnBest.(act);
        g = struct('k', b.k, 'dist', {{b.dist}}, 'weight', {{b.weight}}, 'space', {{b.space}});
    else
        g = struct('k', cfg.knnK, 'dist', {cfg.knnDist}, 'weight', {cfg.knnWeight}, ...
                   'space', {cfg.knnSpace});
    end
end

function [best, rows] = searchGMM(Z, YTr, YVa, classes, grid, prefix, best, rows, meta)
% Z = {train, val, test} feature matrices (PCA space).
    nC = numel(classes);
    logPrior = log(ones(1, nC) / nC);        % equal priors
    for K = grid.K
        for ct = 1:numel(grid.cov)
            for reg = grid.reg
                label = [prefix sprintf('K=%d %s reg=%.0e', K, grid.cov{ct}, reg)];
                try
                    gmms = fitClassGMMs(Z{1}, YTr, classes, K, grid.cov{ct}, reg);
                catch
                    continue                 % too few windows for this K
                end
                sc = valScore(YVa, gmmPosterior(gmms, Z{2}, logPrior), classes);
                rows(end+1) = makeRow(label, sc); %#ok<AGROW>
                if isBetter(sc, best)
                    best = struct('acc', sc.acc, 'macroF1', sc.macroF1, 'logLoss', sc.logLoss, ...
                                  'label', label, 'models', {gmms}, 'K', K, ...
                                  'cov', grid.cov{ct}, 'reg', reg, 'logPrior', logPrior, ...
                                  'test', Z{3}, 'meta', meta);
                end
            end
        end
    end
end

function [best, rows] = searchKNN(S, YTr, YVa, classes, grid, prefix, best, rows, meta)
% S.zscore / S.pca = {train, val, test} feature matrices.
    for si = 1:numel(grid.space)
        sp = S.(grid.space{si});
        for di = 1:numel(grid.dist)
            for wi = 1:numel(grid.weight)
                for k = grid.k
                    if k > size(sp{1}, 1), continue, end
                    label = [prefix sprintf('k=%d %s %s %s', k, grid.dist{di}, ...
                                            grid.weight{wi}, grid.space{si})];
                    try
                        mdl = fitcknn(sp{1}, YTr, 'NumNeighbors', k, ...
                            'Distance', grid.dist{di}, 'DistanceWeight', grid.weight{wi}, ...
                            'Standardize', false, 'Prior', 'uniform', 'BreakTies', 'nearest');
                    catch
                        continue
                    end
                    sc = valScore(YVa, knnProbs(mdl, sp{2}, classes), classes);
                    rows(end+1) = makeRow(label, sc); %#ok<AGROW>
                    if isBetter(sc, best)
                        best = struct('acc', sc.acc, 'macroF1', sc.macroF1, 'logLoss', sc.logLoss, ...
                                      'label', label, 'mdl', mdl, 'space', grid.space{si}, ...
                                      'k', k, 'distance', grid.dist{di}, ...
                                      'weight', grid.weight{wi}, 'test', sp{3}, 'meta', meta);
                    end
                end
            end
        end
    end
end

function S = prepFeatures(FTr, FVa, FTe)
% z-score with training statistics, then PCA (fit on train, 95 % variance,
% at most 15 components) to keep GMM covariances well-conditioned.
    fMu = mean(FTr, 1);   fSd = std(FTr, 0, 1);   fSd(fSd == 0) = 1;
    zTr = (FTr - fMu) ./ fSd;   zVa = (FVa - fMu) ./ fSd;   zTe = (FTe - fMu) ./ fSd;
    ws = warning('off', 'stats:pca:ColRankDefX');      % duplicate features are harmless
    [coeff, ~, ~, ~, explained, pMu] = pca(zTr);
    warning(ws);
    nPC = min([find(cumsum(explained) >= 95, 1), 15, size(coeff, 2)]);
    coeff = coeff(:, 1:nPC);
    S.zscore = {zTr, zVa, zTe};
    S.pca    = {(zTr - pMu) * coeff, (zVa - pMu) * coeff, (zTe - pMu) * coeff};
    S.fMu = fMu;  S.fSd = fSd;  S.pMu = pMu;  S.coeff = coeff;
    S.nPC = nPC;  S.nRaw = size(FTr, 2);
end

function models = fitClassGMMs(Z, Y, classes, K, covType, reg)
    ws = warning;                            % silence "failed to converge" chatter
    cleanup = onCleanup(@() warning(ws));
    warning('off', 'stats:gmdistribution:FailedToConverge');
    warning('off', 'stats:gmdistribution:FailedToConvergeReps');
    models = cell(1, numel(classes));
    for c = 1:numel(classes)
        Zc = Z(Y == classes{c}, :);
        if size(Zc, 1) < 3 * K
            error('only %d windows for %s', size(Zc, 1), classes{c});
        end
        models{c} = fitgmdist(Zc, K, 'CovarianceType', covType, ...
            'RegularizationValue', reg, 'Replicates', 5, ...
            'Options', statset('MaxIter', 1000));
    end
end

function P = gmmPosterior(models, Z, logPrior)
% P(person | window) for every window (rows) and person (columns).
    LL = zeros(size(Z, 1), numel(models));
    for c = 1:numel(models)
        LL(:, c) = gmmLogLik(models{c}, Z) + logPrior(c);
    end
    LL = LL - max(LL, [], 2);
    P  = exp(LL) ./ sum(exp(LL), 2);
end

function L = gmmLogLik(gm, Z)
% Log-likelihood of each row of Z under a gmdistribution, in the log domain.
    [n, d] = size(Z);
    K  = gm.NumComponents;
    Lk = zeros(n, K);
    for k = 1:K
        if gm.SharedCovariance, S = gm.Sigma; else, S = gm.Sigma(:, :, k); end
        if strcmp(gm.CovarianceType, 'diagonal'), S = diag(S); end
        R = chol(S);                         % S = R' * R
        Q = (Z - gm.mu(k, :)) / R;
        Lk(:, k) = log(gm.ComponentProportion(k)) - 0.5 * sum(Q.^2, 2) ...
                   - sum(log(diag(R))) - 0.5 * d * log(2*pi);
    end
    m = max(Lk, [], 2);
    L = m + log(sum(exp(Lk - m), 2));
end

function P = knnProbs(mdl, X, classes)
% Neighbour-vote probabilities, columns reordered to `classes`.
    [~, S] = predict(mdl, X);
    [~, ord] = ismember(classes, cellstr(mdl.ClassNames));
    P = S(:, ord);
end

% =========================================================================
%   Autoregressive models
% =========================================================================
function Xd = downsampleWin(Xc, f)
% Boxcar low-pass (moving average over f samples) then keep every f-th
% sample. Xc: cell of C x T windows.
    Xd = Xc;
    if f <= 1, return, end
    for i = 1:numel(Xc)
        x = movmean(Xc{i}, f, 2);
        Xd{i} = x(:, 1:f:end);
    end
end

function [Phi, Y] = lagMatrix(x, p)
% Regression matrices for one window x (C x T):
%   Y(t,:)   = x(:, t)'                       for t = p+1..T
%   Phi(t,:) = [1, x(:,t-1)', ..., x(:,t-p)']
    [C, T] = size(x);
    n = T - p;
    Phi = ones(n, 1 + C*p);
    for j = 1:p
        Phi(:, 1 + (j-1)*C + (1:C)) = x(:, p+1-j:T-j)';
    end
    Y = x(:, p+1:T)';
end

function mdl = fitARClassifier(Xc, Y, classes, p, type)
% One AR model per person, fitted by (lightly ridged) least squares on all
% of that person's training windows.
%   type 'ar'  : each channel predicted from its own past only, and the
%                prediction errors are treated as independent
%   type 'var' : each channel predicted from the past of all channels,
%                with a full error covariance (vector AR)
    C = size(Xc{1}, 1);
    mdl = struct('p', p, 'type', type, 'classes', {classes}, ...
                 'B', {cell(1, numel(classes))}, 'R', {cell(1, numel(classes))});
    for k = 1:numel(classes)
        idx = find(Y == classes{k});
        [PhiC, YC] = cellfun(@(x) lagMatrix(x, p), Xc(idx), 'UniformOutput', false);
        Phi = vertcat(PhiC{:});
        Yk  = vertcat(YC{:});
        lam = 1e-4 * mean(sum(Phi.^2, 1));
        if strcmp(type, 'var')
            B = (Phi' * Phi + lam * eye(size(Phi, 2))) \ (Phi' * Yk);
        else
            B = zeros(1 + C*p, C);
            for c = 1:C
                cols = [1, 1 + (0:p-1)*C + c];      % intercept + own lags
                Pc = Phi(:, cols);
                B(cols, c) = (Pc' * Pc + lam * eye(numel(cols))) \ (Pc' * Yk(:, c));
            end
        end
        E = Yk - Phi * B;
        S = (E' * E) / size(E, 1);
        if strcmp(type, 'ar'), S = diag(diag(S)); end
        S = S + 1e-6 * mean(diag(S)) * eye(C);
        mdl.B{k} = B;
        mdl.R{k} = chol(S);
    end
end

function LL = arLogLik(mdl, Xc)
% Average log-likelihood per time step of each window (rows) under each
% person's AR model (columns).
    nW = numel(Xc);  nC = numel(mdl.B);
    C  = size(Xc{1}, 1);
    LL = zeros(nW, nC);
    for i = 1:nW
        [Phi, Yw] = lagMatrix(Xc{i}, mdl.p);
        n = size(Yw, 1);
        for k = 1:nC
            Q = (Yw - Phi * mdl.B{k}) / mdl.R{k};
            LL(i, k) = (-0.5 * sum(Q(:).^2) - n * sum(log(diag(mdl.R{k})))) / n ...
                       - 0.5 * C * log(2*pi);
        end
    end
end

function P = arPosterior(LL, beta)
% Softmax of beta * log-likelihood. beta is fitted on the validation set so
% the probabilities are neither over- nor under-confident.
    Z = beta * LL;
    Z = Z - max(Z, [], 2);
    P = exp(Z) ./ sum(exp(Z), 2);
end

function beta = fitBeta(LL, yTrue, classes)
% Pick the scale beta that minimises validation log-loss (calibration).
    [~, it] = ismember(cellstr(yTrue), classes);
    bestLoss = inf;  beta = 1;
    for b = logspace(-2, 3, 51)
        P  = arPosterior(LL, b);
        pt = P(sub2ind(size(P), (1:size(P, 1))', it(:)));
        loss = -mean(log(max(pt, 1e-12)));
        if loss < bestLoss, bestLoss = loss; beta = b; end
    end
end

function [best, rows] = searchARClassifier(XTr, YTr, XVa, YVa, classes, cfg, fsT)
    rows = emptyRows();  best = [];
    for fsA = cfg.arFs
        f = max(1, round(fsT / fsA));
        DTr = downsampleWin(XTr, f);
        DVa = downsampleWin(XVa, f);
        T = size(DTr{1}, 2);
        for p = cfg.arOrders
            if p >= T - 2, continue, end
            for ti = 1:numel(cfg.arTypes)
                type  = cfg.arTypes{ti};
                label = sprintf('%s(%d)@%gHz', upper(type), p, fsT / f);
                try
                    mdl = fitARClassifier(DTr, YTr, classes, p, type);
                catch
                    continue
                end
                mdl.f = f;
                LL   = arLogLik(mdl, DVa);
                beta = fitBeta(LL, YVa, classes);
                sc   = valScore(YVa, arPosterior(LL, beta), classes);
                rows(end+1) = makeRow(label, sc); %#ok<AGROW>
                if isBetter(sc, best)
                    best = struct('acc', sc.acc, 'macroF1', sc.macroF1, 'logLoss', sc.logLoss, ...
                                  'label', label, 'mdl', mdl, 'beta', beta);
                end
            end
        end
    end
end

function F = arFeatures(Xc, p)
% Per-window AR(p) features. For each channel of each (downsampled) window:
% p AR coefficients (least squares on the de-meaned signal) + log of the
% prediction-error variance. Returns nW x C*(p+1).
    nW = numel(Xc);  C = size(Xc{1}, 1);
    F  = zeros(nW, C*(p+1));
    for i = 1:nW
        x = Xc{i};
        T = size(x, 2);
        for c = 1:C
            s = x(c, :)' - mean(x(c, :));
            Phi = zeros(T - p, p);
            for j = 1:p
                Phi(:, j) = s(p+1-j:T-j);
            end
            y = s(p+1:T);
            G = Phi' * Phi;
            a = (G + (1e-6 * trace(G) / p + eps) * eye(p)) \ (Phi' * y);   % ridge for flat signals
            r = y - Phi * a;
            F(i, (c-1)*(p+1) + (1:p+1)) = [a', log(mean(r.^2) + 1e-12)];
        end
    end
end

% =========================================================================
%   Search / scoring helpers
% =========================================================================
function s = valScore(yTrue, P, classes)
    m = evalMetrics(yTrue, probsToLabels(P, classes), classes);
    c = confidenceStats(yTrue, P, classes);
    s = struct('acc', m.acc, 'macroF1', m.macroF1, 'logLoss', c.logLoss);
end

function tf = isBetter(a, b)
% Higher validation macro-F1 wins; ties go to the lower validation log-loss.
    if isempty(b), tf = true; return, end
    tol = 1e-9;
    tf = a.macroF1 > b.macroF1 + tol || ...
         (abs(a.macroF1 - b.macroF1) <= tol && a.logLoss < b.logLoss);
end

function r = emptyRows()
    r = struct('Settings', {}, 'ValAcc_pct', {}, 'ValMacroF1_pct', {}, 'ValLogLoss', {});
end

function r = makeRow(label, sc)
    r = struct('Settings', string(label), 'ValAcc_pct', round(100*sc.acc, 1), ...
               'ValMacroF1_pct', round(100*sc.macroF1, 1), 'ValLogLoss', round(sc.logLoss, 3));
end

function printSearch(rows, ttl, topN)
    if isempty(rows)
        fprintf('%s search: no setting could be trained.\n', ttl);
        return
    end
    T = sortrows(struct2table(rows), {'ValMacroF1_pct', 'ValLogLoss'}, {'descend', 'ascend'});
    fprintf('%s search - top %d of %d settings (validation set):\n', ...
            ttl, min(topN, height(T)), height(T));
    disp(T(1:min(topN, height(T)), :))
end

function out = packModel(best, rows)
% Winning model for saving: drop cached test data, attach the search table.
    if isempty(best), out = []; return, end
    out = best;
    if isfield(out, 'test'), out = rmfield(out, 'test'); end
    out.search = struct2table(rows);
end

function y = probsToLabels(P, classes)
    [~, idx] = max(P, [], 2);
    y = categorical(reshape(classes(idx), [], 1), classes);
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

% =========================================================================
%   Features, metrics, reporting
% =========================================================================
function X = imuToWorld(t, acc, gyrDeg, fs)
% Body-frame accel (g) + gyro (deg/s) -> world frame, gravity removed,
% horizontal axes aligned to the heading. Returns N x 6:
%   [aFwd aLat aZ (g),  wFwd wLat wZ (deg/s)]
    q      = mahony6(t, acc, gyrDeg);
    accLin = rotateToWorld(q, acc) - [0 0 1];
    gyrW   = rotateToWorld(q, gyrDeg);
    [accLin(:, 1:2), theta] = alignHeading(accLin(:, 1:2), fs, 4);
    c = cos(theta);  s = sin(theta);
    gyrW(:, 1:2) = [c.*gyrW(:, 1) + s.*gyrW(:, 2), -s.*gyrW(:, 1) + c.*gyrW(:, 2)];
    X = [accLin gyrW];
end

function F = windowFeatures(Xc, fs)
% Hand-crafted features per window (Xc: cell of C x W).
% Per channel: mean, std, range, mean |diff|, dominant freq,
% power fraction 0.3-3 Hz, power fraction 3-15 Hz. Plus two cross-channel
% features: std of horizontal accel magnitude, mean of 3-D accel magnitude.
    nW = numel(Xc);
    [C, W] = size(Xc{1});
    f    = (0:W-1)' * fs / W;
    half = 2:floor(W/2) + 1;             % skip DC
    f    = f(half);
    lo   = f >= 0.3 & f < 3;
    hi   = f >= 3   & f < min(15, fs/2);
    F = zeros(nW, 7*C + 2);
    for i = 1:nW
        x   = Xc{i}';                    % W x C
        mu  = mean(x, 1);
        P   = abs(fft(x - mu)).^2;
        P   = P(half, :);
        [~, k] = max(P, [], 1);
        tot = sum(P, 1) + eps;
        F(i, :) = [mu, std(x, 0, 1), max(x, [], 1) - min(x, [], 1), ...
                   mean(abs(diff(x, 1, 1)), 1), f(k)', ...
                   sum(P(lo, :), 1) ./ tot, sum(P(hi, :), 1) ./ tot, ...
                   std(hypot(x(:, 1), x(:, 2))), mean(vecnorm(x(:, 1:3), 2, 2))];
    end
end

function c = confidenceStats(yTrue, P, classes)
% Confidence summaries for per-window probabilities P (N x nC).
    [~, it]  = ismember(cellstr(yTrue), classes);
    [conf, ip] = max(P, [], 2);
    pTrue    = P(sub2ind(size(P), (1:size(P, 1))', it(:)));
    c.conf        = conf;
    c.correct     = ip(:) == it(:);
    c.meanConf    = mean(conf);
    c.confCorrect = mean(conf(c.correct));
    c.confWrong   = mean(conf(~c.correct));       % NaN if never wrong
    c.pTrue       = mean(pTrue);
    c.logLoss     = -mean(log(max(pTrue, 1e-12)));
end

function T = recordingTable(fileIdx, P, rec, classes)
% Average window probabilities over each recording's test windows.
    ids = unique(fileIdx)';
    n = numel(ids);
    name = strings(n, 1);  truth = strings(n, 1);  pred = strings(n, 1);
    conf = zeros(n, 1);    nWin  = zeros(n, 1);    Pm   = zeros(n, numel(classes));
    for j = 1:n
        sel = fileIdx == ids(j);
        Pm(j, :) = mean(P(sel, :), 1);
        [conf(j), k] = max(Pm(j, :));
        name(j)  = rec(ids(j)).name;
        truth(j) = rec(ids(j)).subject;
        pred(j)  = classes{k};
        nWin(j)  = nnz(sel);
    end
    T = table(name, truth, pred, round(100*conf, 1), nWin, ...
        'VariableNames', {'Recording', 'TruePerson', 'Predicted', 'Confidence_pct', 'Windows'});
    for k = 1:numel(classes)
        T.(['P_' classes{k} '_pct']) = round(100*Pm(:, k), 1);
    end
end

function plotConfidence(ax, c, nC, ttl)
    edges = linspace(1/nC, 1, 16);
    hold(ax, 'on')
    histogram(ax, c.conf(c.correct),  edges, 'FaceColor', [0.2 0.6 0.2], 'DisplayName', 'Correct');
    histogram(ax, c.conf(~c.correct), edges, 'FaceColor', [0.85 0.2 0.2], 'DisplayName', 'Wrong');
    hold(ax, 'off')
    xlabel(ax, 'Top probability');  ylabel(ax, 'Windows');
    title(ax, ttl);  legend(ax, 'Location', 'northwest');  grid(ax, 'on');  box(ax, 'on')
end

function m = evalMetrics(yTrue, yPred, classes)
    nC = numel(classes);
    [~, it] = ismember(cellstr(yTrue), classes);
    [~, ip] = ismember(cellstr(yPred), classes);
    C = accumarray([it(:) ip(:)], 1, [nC nC]);   % rows = true, cols = predicted
    tp = diag(C);
    m.confusion = C;
    m.precision = tp ./ max(sum(C, 1)', 1);
    m.recall    = tp ./ max(sum(C, 2), 1);
    m.f1        = 2 * m.precision .* m.recall ./ max(m.precision + m.recall, eps);
    m.support   = sum(C, 2);
    m.acc       = sum(tp) / max(sum(C(:)), 1);
    m.macroF1   = mean(m.f1(m.support > 0));
end

function T = perClassTable(m, classes)
    T = table(categorical(classes(:)), round(100*m.precision, 1), ...
              round(100*m.recall, 1), round(100*m.f1, 1), m.support, ...
              'VariableNames', {'Person', 'Precision_pct', 'Recall_pct', 'F1_pct', 'N'});
end

% =========================================================================
%   Orientation / frame helpers (copied from plot_imu.m)
% =========================================================================
function [xyOut, theta] = alignHeading(xy, fs, winSec)
% Rotate horizontal world-frame vectors into a forward/lateral frame that
% follows the walking direction (sliding-window PCA on x/y).
    x = xy(:, 1);  y = xy(:, 2);
    w  = max(3, round(winSec * fs));
    mx = movmean(x, w);   my = movmean(y, w);
    cxx = movmean(x.^2, w) - mx.^2;
    cyy = movmean(y.^2, w) - my.^2;
    cxy = movmean(x.*y, w) - mx.*my;

    phi = atan2(2*cxy, cxx - cyy);

    energy = cxx + cyy;
    phi(energy < 0.05 * max(energy)) = NaN;
    if all(isnan(phi))
        phi(:) = 0;
    end
    phi = fillmissing(phi, 'previous');
    phi = fillmissing(phi, 'next');

    phi   = unwrap(phi);
    theta = movmean(phi, w) / 2;

    fwd =  cos(theta).*x + sin(theta).*y;
    lat = -sin(theta).*x + cos(theta).*y;
    xyOut = [fwd lat];
end

function [Q, eul] = mahony6(t, acc, gyrDeg)
% Mahony complementary filter for a 6-axis IMU (body -> world quaternions).
    Kp   = 1.0;
    Ki   = 0.05;
    gate = 0.3;

    N   = size(acc, 1);
    gyr = deg2rad(gyrDeg);
    dt  = [median(diff(t)); diff(t)];

    a0 = mean(acc(1:min(N, max(1, round(0.1 / median(diff(t))))), :), 1);
    r  = atan2(a0(2), a0(3));
    p  = atan2(-a0(1), hypot(a0(2), a0(3)));
    q  = [cos(r/2)*cos(p/2), sin(r/2)*cos(p/2), cos(r/2)*sin(p/2), -sin(r/2)*sin(p/2)];

    I = [0 0 0];
    Q = zeros(N, 4);
    for k = 1:N
        w = gyr(k, :);
        a = acc(k, :);
        n = norm(a);
        if abs(n - 1) < gate
            a = a / n;
            v = [2*(q(2)*q(4) - q(1)*q(3)), ...
                 2*(q(1)*q(2) + q(3)*q(4)), ...
                 q(1)^2 - q(2)^2 - q(3)^2 + q(4)^2];
            e = cross(a, v);
            I = I + Ki * e * dt(k);
            w = w + Kp * e;
        end
        w = w + I;
        qd = 0.5 * quatmul(q, [0 w]);
        q  = q + qd * dt(k);
        q  = q / norm(q);
        Q(k, :) = q;
    end

    w = Q(:,1); x = Q(:,2); y = Q(:,3); z = Q(:,4);
    roll  = atan2(2*(w.*x + y.*z), 1 - 2*(x.^2 + y.^2));
    pitch = asin(max(-1, min(1, 2*(w.*y - z.*x))));
    yaw   = atan2(2*(w.*z + x.*y), 1 - 2*(y.^2 + z.^2));
    eul   = rad2deg([roll pitch yaw]);
end

function c = quatmul(a, b)
    c = [a(1)*b(1) - a(2)*b(2) - a(3)*b(3) - a(4)*b(4), ...
         a(1)*b(2) + a(2)*b(1) + a(3)*b(4) - a(4)*b(3), ...
         a(1)*b(3) - a(2)*b(4) + a(3)*b(1) + a(4)*b(2), ...
         a(1)*b(4) + a(2)*b(3) - a(3)*b(2) + a(4)*b(1)];
end

function aW = rotateToWorld(Q, a)
    w = Q(:,1); x = Q(:,2); y = Q(:,3); z = Q(:,4);
    ax = a(:,1); ay = a(:,2); az = a(:,3);
    aW = [(1 - 2*(y.^2 + z.^2)).*ax + 2*(x.*y - w.*z).*ay + 2*(x.*z + w.*y).*az, ...
          2*(x.*y + w.*z).*ax + (1 - 2*(x.^2 + z.^2)).*ay + 2*(y.*z - w.*x).*az, ...
          2*(x.*z - w.*y).*ax + 2*(y.*z + w.*x).*ay + (1 - 2*(x.^2 + y.^2)).*az];
end