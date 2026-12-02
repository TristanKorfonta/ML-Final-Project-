%% classifyGaitGMM.m
% Gaussian-mixture identification: one mixture per participant, fitted to
% that participant's standardized training windows. A test window goes to
% the participant whose mixture gives it the highest log density (equal
% class priors, so this is the maximum-likelihood participant).
%
% What the built-ins do
%   fitgmdist  - fits a mixture by Expectation-Maximization. 'Start','plus'
%                seeds each replicate with k-means++ (built in, so k_means2.m
%                and its figures are not needed); 'Replicates' runs several
%                initializations and keeps the best log-likelihood;
%                'RegularizationValue' adds a small constant to every
%                variance so a nearly constant feature cannot collapse a
%                component.
% What is written by hand
%   gmmLogDensity - per-participant log density from the fitted parameters
%                   (mu, Sigma, proportions) with log-sum-exp.
%   gaitTrialVote - majority vote per recording with a fixed tie-breaker.
%
% Note: inside one participant's model, a component posterior is the
% membership of a window in a component of THAT participant's mixture. It
% is not a participant probability; classification compares the
% per-participant log densities.
%
% Requires Statistics and Machine Learning Toolbox (R2021b or later).

%% Settings
manifestPath  = "gait_manifest.csv";
opts = gaitDefaultOptions();
opts.Tune     = false;            % true -> choose the component count by grouped CV
numComponents = 2;                % set to 1 for the single-Gaussian baseline
componentCandidates = [1 2 3];    % only used when opts.Tune is true
gmmSettings.CovarianceType      = "diagonal";
gmmSettings.RegularizationValue = 1e-2;   % in standardized units
gmmSettings.Replicates          = 5;
gmmSettings.MaxIter             = 1000;
rng(opts.Seed);

%% Shared preprocessing (same windows for every model)
D = gaitPrepareData(manifestPath, opts);
isTrain = D.Windows.Split == "train";
isTest  = D.Windows.Split == "test";
Xtrain = D.Features(isTrain, :);
Xtest  = D.Features(isTest, :);
ytrain = D.Windows.Participant(isTrain);
classes = D.ClassOrder;

%% Standardize with training statistics only (same rule as KNN)
[mu, sigma] = gaitStandardizer(Xtrain);
Ztrain = (Xtrain - mu) ./ sigma;
Ztest  = (Xtest  - mu) ./ sigma;

%% Optional: choose the component count with folds inside the training set
if opts.Tune
    trainW = D.Windows(isTrain, :);
    folds = gaitGroupedFolds(trainW);
    if isempty(folds)
        warning("Tuning skipped: no participant has two training recordings. Using %d component(s).", numComponents);
    else
        score = zeros(numel(componentCandidates), 2);
        for a = 1:numel(componentCandidates)
            for f = 1:numel(folds)
                [m_f, s_f] = gaitStandardizer(Xtrain(folds(f).Fit, :));
                models = fitParticipantGMMs((Xtrain(folds(f).Fit, :) - m_f) ./ s_f, ...
                    ytrain(folds(f).Fit), classes, componentCandidates(a), gmmSettings);
                [~, p] = scoreParticipantGMMs(models, (Xtrain(folds(f).Val, :) - m_f) ./ s_f, classes);
                truth = trainW.Participant(folds(f).Val);
                [~, tT, tP] = gaitTrialVote(trainW.TrialKey(folds(f).Val), truth, p, classes);
                score(a, :) = score(a, :) + [sum(tT == tP), sum(p == truth)];
            end
        end
        [~, order] = sortrows([-score, componentCandidates(:)]);
        numComponents = componentCandidates(order(1));
        disp(table(componentCandidates(:), score(:, 1), score(:, 2), ...
            'VariableNames', ["Components","ValTrialsCorrect","ValWindowsCorrect"]));
        fprintf("Selected %d component(s) from %d training-only folds.\n", numComponents, numel(folds));
    end
end

%% Fit one mixture per participant
gmModels = fitParticipantGMMs(Ztrain, ytrain, classes, numComponents, gmmSettings);

% training-side summary (BIC is reported for reference, not used to select)
fitSummary = table(classes, cellfun(@(g) g.NumComponents, gmModels), ...
    cellfun(@(g) g.NumIterations, gmModels), cellfun(@(g) g.Converged, gmModels), ...
    cellfun(@(g) g.BIC, gmModels), ...
    'VariableNames', ["Participant","Components","Iterations","Converged","BIC"]);
disp(fitSummary);

%% Score test windows: log p(x | participant), equal priors
[logDensity, predictedWindows] = scoreParticipantGMMs(gmModels, Ztest, classes);

% Check the hand-written scores against MATLAB's pdf where pdf does not underflow
maxDiff = 0;
for c = 1:numel(classes)
    p = pdf(gmModels{c}, Ztest);
    ok = p > realmin;
    if any(ok)
        maxDiff = max(maxDiff, max(abs(log(p(ok)) - logDensity(ok, c))));
    end
end
fprintf("Max |log pdf - gmmLogDensity| on non-underflowing points: %.3g\n", maxDiff);

%% Evaluate (same three results for every model)
resultsGMM   = gaitEvaluate(sprintf("GMM (%d component(s), diagonal)", numComponents), ...
    D.Windows(isTest, :), predictedWindows, classes);
trialResults = resultsGMM.TrialTable(:, ["TrialID","TrueParticipant","PredictedParticipant","NumWindows"]);

%% ------------------------------------------------------------------------
function models = fitParticipantGMMs(Z, y, classes, numComponents, s)
% Fit fitgmdist separately to each participant's windows.
models = cell(numel(classes), 1);
for c = 1:numel(classes)
    Zc = Z(y == classes(c), :);
    if size(Zc, 1) <= size(Zc, 2)
        error("gait:gmm", ...
            "Participant %s has %d training windows but fitgmdist needs more windows than the %d features. Add training walking time (~%d s) for this participant.", ...
            classes(c), size(Zc, 1), size(Zc, 2), size(Zc, 2) + 2);
    end
    try
        models{c} = fitgmdist(Zc, numComponents, ...
            "CovarianceType", s.CovarianceType, ...
            "SharedCovariance", false, ...
            "RegularizationValue", s.RegularizationValue, ...
            "Replicates", s.Replicates, ...
            "Start", "plus", ...
            "Options", statset("MaxIter", s.MaxIter));
    catch err
        error("gait:gmm", "fitgmdist failed for participant %s with %d component(s): %s", ...
            classes(c), numComponents, err.message);
    end
end
end

function [logDensity, predicted] = scoreParticipantGMMs(models, Z, classes)
% logDensity(n, c) = log p(window n | participant c's mixture)
% Prediction = argmax over participants (equal priors). max() keeps the
% first maximum, so an exact tie goes to the earlier participant in
% classes, the same fixed order used everywhere else.
N = size(Z, 1);
K = numel(classes);
D = size(Z, 2);
logDensity = zeros(N, K);
for c = 1:K
    g = models{c};
    sigma2 = reshape(g.Sigma, D, g.NumComponents).';   % diagonal: 1-by-D-by-K -> K-by-D
    logDensity(:, c) = gmmLogDensity(Z, g.mu, sigma2, g.ComponentProportion);
end
[~, best] = max(logDensity, [], 2);
predicted = classes(best);
end
