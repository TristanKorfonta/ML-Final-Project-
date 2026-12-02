%% classifyGaitKNN.m
% K-nearest-neighbor identification of the participant who produced a
% walking recording, from the 32 window features (extractGaitFeatures).
%
% Pipeline
%   1) gaitPrepareData: manifest checks, shared 2 s / 1 s-hop windows,
%      features. The same windows are used by the GMM and CNN scripts.
%   2) Standardize every feature with the TRAINING mean and std only.
%   3) fitcknn: Euclidean distance, k = 3, ties broken by the nearest
%      neighbor. (Built-in: stores the training windows; predict finds the
%      k closest by Euclidean distance and takes the majority label.)
%   4) gaitEvaluate: trial-level majority vote (primary), window accuracy,
%      trial-level confusion matrix, and a per-recording table.
%
% Requires Statistics and Machine Learning Toolbox (R2021b or later).

%% Settings
manifestPath = "gait_manifest.csv";   % columns: File, Participant, Activity, Split
opts = gaitDefaultOptions();
opts.Tune = false;                    % true -> choose k by grouped CV on training recordings
numNeighbors = 3;                     % starting value from the brief
kCandidates  = [1 3 5 7 9];           % only used when opts.Tune is true
rng(opts.Seed);

%% Shared preprocessing (same windows for every model)
D = gaitPrepareData(manifestPath, opts);
isTrain = D.Windows.Split == "train";
isTest  = D.Windows.Split == "test";

% predictors are the numeric features only - no participant or trial IDs
Xtrain = D.Features(isTrain, :);
Xtest  = D.Features(isTest, :);
ytrain = categorical(D.Windows.Participant(isTrain), D.ClassOrder);

%% Standardize with training statistics only
[mu, sigma] = gaitStandardizer(Xtrain);
Ztrain = (Xtrain - mu) ./ sigma;
Ztest  = (Xtest  - mu) ./ sigma;

%% Optional: choose k with leave-one-recording-out folds inside the training set
if opts.Tune
    trainW = D.Windows(isTrain, :);
    folds = gaitGroupedFolds(trainW);
    if isempty(folds)
        warning("Tuning skipped: no participant has two training recordings. Using k = %d.", numNeighbors);
    else
        score = zeros(numel(kCandidates), 2);   % [trial correct, window correct]
        for a = 1:numel(kCandidates)
            for f = 1:numel(folds)
                % refit the standardizer on the fold's fitting part only
                [m_f, s_f] = gaitStandardizer(Xtrain(folds(f).Fit, :));
                mdl = fitcknn((Xtrain(folds(f).Fit, :) - m_f) ./ s_f, ytrain(folds(f).Fit), ...
                    "NumNeighbors", kCandidates(a), "Distance", "euclidean", ...
                    "BreakTies", "nearest", "Standardize", false);
                p = string(predict(mdl, (Xtrain(folds(f).Val, :) - m_f) ./ s_f));
                truth = trainW.Participant(folds(f).Val);
                [~, tT, tP] = gaitTrialVote(trainW.TrialKey(folds(f).Val), truth, p, D.ClassOrder);
                score(a, :) = score(a, :) + [sum(tT == tP), sum(p == truth)];
            end
        end
        % best trial-level score; ties -> better window score; then smaller k
        [~, order] = sortrows([-score, kCandidates(:)]);
        numNeighbors = kCandidates(order(1));
        disp(table(kCandidates(:), score(:, 1), score(:, 2), ...
            'VariableNames', ["k","ValTrialsCorrect","ValWindowsCorrect"]));
        fprintf("Selected k = %d from %d training-only folds.\n", numNeighbors, numel(folds));
    end
end

%% Fit and predict
KNN = fitcknn(Ztrain, ytrain, ...
    "NumNeighbors", numNeighbors, ...
    "Distance", "euclidean", ...
    "BreakTies", "nearest", ...       % tie among classes -> class of the closest neighbor
    "Standardize", false, ...         % already standardized with training statistics
    "ClassNames", categorical(D.ClassOrder, D.ClassOrder));
predictedWindows = predict(KNN, Ztest);

%% Evaluate (same three results for every model)
resultsKNN   = gaitEvaluate(sprintf("KNN (k = %d)", numNeighbors), D.Windows(isTest, :), predictedWindows, D.ClassOrder);
trialResults = resultsKNN.TrialTable(:, ["TrialID","TrueParticipant","PredictedParticipant","NumWindows"]);
