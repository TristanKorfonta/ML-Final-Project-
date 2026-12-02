%% ML.m  Person identification (Cam / Trev / Trist) from 6-axis IMU logs,
%        with a confidence score for every prediction.
%
% Pipeline
%   1) Preprocess every CSV into the world frame (same idea as plot_imu.m):
%        Mahony orientation -> rotate accel AND gyro into the world frame
%        -> remove gravity -> rotate horizontal axes to the walking heading
%        (removes yaw drift). Result per sample: [aFwd aLat aZ wFwd wLat wZ].
%   2) Resample all files to one common rate, cut each file into
%      Training / Validation / Testing BEFORE windowing (so no window is
%      shared between sets), then cut fixed-length windows.
%   3) Train a 1-D CNN and a GMM classifier to predict WHO is wearing the
%      sensor. Both give a probability for every person:
%        - per window      : P(Cam), P(Trev), P(Trist) for each 2 s window
%        - per recording   : window probabilities averaged over the file's
%                            test windows -> "this file is Trev, 87 % sure"
%
% File names must look like  <Subject>_<Activity>_<n>.csv
%   e.g. Cam_Sat_1.csv, Trev_Walk_1-1.csv  ->  label = Cam / Trev / Trist
%
% Requires: Deep Learning Toolbox (CNN), Statistics and Machine Learning
% Toolbox (GMM: fitgmdist, pca).

clear; clc; close all; rng(0);

%% ---------------------------- Settings ----------------------------------
cfg.dataDir     = pwd;           % folder holding the CSVs
cfg.pattern     = '*_*_*.csv';
cfg.winSec      = 2.0;           % window length (s)
cfg.hopSec      = 1.0;           % hop between windows (s) -> 50 % overlap
cfg.fractions   = [0.70 0.15 0.15];   % train / val / test share of EVERY file
cfg.gmmMaxK     = 4;             % max Gaussian components per person to try
cfg.cnnEpochs   = 40;
cfg.batchSize   = 32;

splits = {'train', 'val', 'test'};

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

    r.name     = name;
    r.subject  = parts{1};
    r.activity = parts{2};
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
classes = unique({rec.subject});            % sorted cellstr, e.g. {'Cam','Trev','Trist'}
nC  = numel(classes);
W   = round(cfg.winSec * fsT);
H   = round(cfg.hopSec * fsT);
fprintf('\nCommon rate %d Hz, window %d samples (%.1f s), hop %d samples\n', fsT, W, cfg.winSec, H);
fprintf('People: %s\n', strjoin(classes, ', '));

%% -------------- 2) Split into Train / Val / Test, then window ------------
% Every recording contributes to all three sets (first 70 % / next 15 % /
% last 15 % in time), so every person and every activity is in each set.
for s = 1:3
    D.(splits{s}).X = {};
    D.(splits{s}).y = {};
    D.(splits{s}).f = zeros(0, 1);          % which recording each window came from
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
if any(countcats(D.train.Y) == 0)
    error('A person has no training windows - check the split settings.');
end

fprintf('\nWindows per split:\n');
disp(table(categorical(classes(:)), countcats(D.train.Y), countcats(D.val.Y), ...
           countcats(D.test.Y), 'VariableNames', {'Person', 'Train', 'Val', 'Test'}))

%% -------------------------------- 3a) CNN --------------------------------
% Per-channel z-score using training statistics only
allTr = cat(2, D.train.X{:});
chMu  = mean(allTr, 2);
chSd  = std(allTr, 0, 2);   chSd(chSd == 0) = 1;
normC = @(Xc) cellfun(@(x) (x - chMu) ./ chSd, Xc, 'UniformOutput', false);
XTr = normC(D.train.X);   XVa = normC(D.val.X);   XTe = normC(D.test.X);

% Weights so a person with longer recordings doesn't dominate
cnt  = countcats(D.train.Y);
clsW = numel(D.train.Y) ./ (nC * cnt);

nCh = size(XTr{1}, 1);
layers = [
    sequenceInputLayer(nCh, 'MinLength', W, 'Normalization', 'none')
    convolution1dLayer(7, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(2, 'Stride', 2)
    convolution1dLayer(5, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(2, 'Stride', 2)
    convolution1dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    globalAveragePooling1dLayer
    dropoutLayer(0.3)
    fullyConnectedLayer(nC)
    softmaxLayer
    classificationLayer('Classes', classes, 'ClassWeights', clsW)];

opts = trainingOptions('adam', ...
    'MaxEpochs',           cfg.cnnEpochs, ...
    'MiniBatchSize',       cfg.batchSize, ...
    'InitialLearnRate',    1e-3, ...
    'L2Regularization',    1e-4, ...
    'Shuffle',             'every-epoch', ...
    'ValidationData',      {XVa, D.val.Y}, ...
    'ValidationFrequency', max(1, floor(numel(XTr) / cfg.batchSize)), ...
    'ValidationPatience',  8, ...
    'OutputNetwork',       'best-validation-loss', ...
    'Plots',               'training-progress', ...
    'Verbose',             false);

fprintf('Training CNN on %d windows...\n', numel(XTr));
net = trainNetwork(XTr, D.train.Y, layers, opts);

% Softmax scores = per-person probabilities; reorder columns to `classes`
[~, ordCNN] = ismember(classes, cellstr(net.Layers(end).Classes));
[~, PVaCNN] = classify(net, XVa, 'MiniBatchSize', 64);
[~, PTeCNN] = classify(net, XTe, 'MiniBatchSize', 64);
PVaCNN = PVaCNN(:, ordCNN);   PTeCNN = PTeCNN(:, ordCNN);

%% -------------------------------- 3b) GMM --------------------------------
% One GMM per person on hand-crafted window features. Posterior
% P(person | window) comes from Bayes' rule on the GMM log-likelihoods
% (equal priors).
FTr = windowFeatures(D.train.X, fsT);
FVa = windowFeatures(D.val.X,   fsT);
FTe = windowFeatures(D.test.X,  fsT);

fMu = mean(FTr, 1);   fSd = std(FTr, 0, 1);   fSd(fSd == 0) = 1;
zf  = @(F) (F - fMu) ./ fSd;

% PCA (fit on train) keeps the GMM covariance estimates well-conditioned
[coeff, ~, ~, ~, explained, pMu] = pca(zf(FTr));
nPC = min([find(cumsum(explained) >= 95, 1), 15, size(coeff, 2)]);
proj = @(F) (zf(F) - pMu) * coeff(:, 1:nPC);
ZTr = proj(FTr);   ZVa = proj(FVa);   ZTe = proj(FTe);
fprintf('\nGMM features: %d raw -> %d PCA components (95 %% variance)\n', size(FTr, 2), nPC);

logPrior = log(ones(1, nC) / nC);
best.f1 = -inf;
covTypes = {'diagonal', 'full'};
for ct = 1:numel(covTypes)
    for K = 1:cfg.gmmMaxK
        try
            models = fitClassGMMs(ZTr, D.train.Y, classes, K, covTypes{ct});
        catch err
            fprintf('  K=%d %-8s : fit failed (%s)\n', K, covTypes{ct}, err.message);
            continue
        end
        mv = evalMetrics(D.val.Y, probsToLabels(gmmPosterior(models, ZVa, logPrior), classes), classes);
        fprintf('  K=%d %-8s : val acc %5.1f %%, macro-F1 %5.1f %%\n', ...
                K, covTypes{ct}, 100*mv.acc, 100*mv.macroF1);
        if mv.macroF1 > best.f1
            best = struct('f1', mv.macroF1, 'K', K, 'cov', covTypes{ct}, 'models', {models});
        end
    end
end
fprintf('Selected GMM: K=%d, %s covariance\n', best.K, best.cov);

PVaGMM = gmmPosterior(best.models, ZVa, logPrior);
PTeGMM = gmmPosterior(best.models, ZTe, logPrior);

%% ----------------------------- Results ----------------------------------
yTeCNN = probsToLabels(PTeCNN, classes);
yTeGMM = probsToLabels(PTeGMM, classes);
mCNN = evalMetrics(D.test.Y, yTeCNN, classes);
mGMM = evalMetrics(D.test.Y, yTeGMM, classes);
cCNN = confidenceStats(D.test.Y, PTeCNN, classes);
cGMM = confidenceStats(D.test.Y, PTeGMM, classes);

fprintf('\n=========== TEST RESULTS (%d test windows) ===========\n', numel(D.test.Y));
disp(table(["CNN"; "GMM"], ...
     round(100*[mCNN.acc;          mGMM.acc], 1), ...
     round(100*[mCNN.macroF1;      mGMM.macroF1], 1), ...
     round(100*[cCNN.meanConf;     cGMM.meanConf], 1), ...
     round(100*[cCNN.confCorrect;  cGMM.confCorrect], 1), ...
     round(100*[cCNN.confWrong;    cGMM.confWrong], 1), ...
     round(100*[cCNN.pTrue;        cGMM.pTrue], 1), ...
     round([cCNN.logLoss;          cGMM.logLoss], 3), ...
     'VariableNames', {'Model', 'Accuracy_pct', 'MacroF1_pct', 'MeanConf_pct', ...
                       'ConfWhenRight_pct', 'ConfWhenWrong_pct', 'ProbOnTruePerson_pct', 'LogLoss'}))
fprintf(['  MeanConf          = average top probability per window\n' ...
         '  ProbOnTruePerson  = average probability given to the correct person\n' ...
         '  A well-behaved model is confident when right and unsure when wrong.\n\n']);

fprintf('CNN per person:\n');  disp(perClassTable(mCNN, classes))
fprintf('GMM per person:\n');  disp(perClassTable(mGMM, classes))

% Who is each recording? Average the window probabilities over its test windows
fprintf('CNN - who is in each recording (test windows only):\n');
disp(recordingTable(D.test.f, PTeCNN, rec, classes))
fprintf('GMM - who is in each recording (test windows only):\n');
disp(recordingTable(D.test.f, PTeGMM, rec, classes))

% Figures: confusion matrices + confidence distributions
fig = figure('Name', 'Person ID - test set', 'NumberTitle', 'off', 'Color', 'w');
tl  = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact');
title(tl, 'Person identification - test set')
nexttile(tl);
confusionchart(D.test.Y, yTeCNN, 'Title', sprintf('CNN  (acc %.1f %%)', 100*mCNN.acc), ...
    'RowSummary', 'row-normalized', 'ColumnSummary', 'column-normalized');
nexttile(tl);
confusionchart(D.test.Y, yTeGMM, 'Title', sprintf('GMM  (acc %.1f %%)', 100*mGMM.acc), ...
    'RowSummary', 'row-normalized', 'ColumnSummary', 'column-normalized');
plotConfidence(nexttile(tl), cCNN, nC, 'CNN confidence per window');
plotConfidence(nexttile(tl), cGMM, nC, 'GMM confidence per window');


%% ========================================================================
%                              LOCAL FUNCTIONS
%  ========================================================================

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

% -------------------------------------------------------------------------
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

% -------------------------------------------------------------------------
function models = fitClassGMMs(Z, Y, classes, K, covType)
    models = cell(1, numel(classes));
    for c = 1:numel(classes)
        Zc = Z(Y == classes{c}, :);
        if size(Zc, 1) < 3 * K
            error('only %d windows for %s', size(Zc, 1), classes{c});
        end
        models{c} = fitgmdist(Zc, K, 'CovarianceType', covType, ...
            'RegularizationValue', 1e-3, 'Replicates', 5, ...
            'Options', statset('MaxIter', 1000));
    end
end

function P = gmmPosterior(models, Z, logPrior)
% P(person | window) for every window (rows) and person (columns).
    LL = zeros(size(Z, 1), numel(models));
    for c = 1:numel(models)
        LL(:, c) = gmmLogLik(models{c}, Z) + logPrior(c);
    end
    LL = LL - max(LL, [], 2);            % log-sum-exp for numerical safety
    P  = exp(LL) ./ sum(exp(LL), 2);
end

function L = gmmLogLik(gm, Z)
% Log-likelihood of each row of Z under a gmdistribution, computed in the
% log domain (pdf() underflows to 0 in higher dimensions).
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

function y = probsToLabels(P, classes)
    [~, idx] = max(P, [], 2);
    y = categorical(reshape(classes(idx), [], 1), classes);
end

% -------------------------------------------------------------------------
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
    xlabel(ax, 'Top probability (confidence)');  ylabel(ax, 'Windows');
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