%% classifyGaitCNN.m
% 1D convolutional network on the raw six-axis waveform of each window.
% Same conv -> batch norm -> ReLU -> max-pool blocks and Adam settings as
% CNN_partc.m, but the convolutions run along time (convolution1dLayer)
% over a 6-channel signal instead of over a 28 x 28 image.
%
% Input per window: [ax ay az gx gy gz] interpolated onto a uniform 100 Hz
% grid, 6 channels x 200 samples (done in gaitTrialWindows using real
% bracketing samples from the same recording, never across its ends).
% The windows are the same common set used by the KNN and GMM scripts.
%
% Requires Deep Learning Toolbox (R2021b or later for convolution1dLayer,
% maxPooling1dLayer, globalAveragePooling1dLayer and sequenceInputLayer
% 'MinLength'). trainNetwork/classify still work in newer releases; MATLAB
% recommends trainnet/minibatchpredict from R2024a, which would need the
% classificationLayer removed.

%% Settings
manifestPath = "gait_manifest.csv";
opts = gaitDefaultOptions();
showTrainingPlot = true;
rng(opts.Seed);

%% Shared preprocessing (same windows for every model)
D = gaitPrepareData(manifestPath, opts);
isTrain = D.Windows.Split == "train";
isTest  = D.Windows.Split == "test";
classes = D.ClassOrder;
numClasses = numel(classes);

Wtrain = D.Wave(:, :, isTrain);    % 6 x 200 x Ntrain
Wtest  = D.Wave(:, :, isTest);     % 6 x 200 x Ntest

%% Normalize each channel with training statistics only
% one mean and one std per channel, over all training windows and samples
[chMean, chStd] = gaitStandardizer(Wtrain, [2 3]);   % 6 x 1 each
Wtrain = (Wtrain - chMean) ./ chStd;
Wtest  = (Wtest  - chMean) ./ chStd;

% trainNetwork takes sequences as an N x 1 cell array of (channels x time)
XTrain = squeeze(num2cell(Wtrain, [1 2]));
XTest  = squeeze(num2cell(Wtest,  [1 2]));
if isrow(XTrain), XTrain = XTrain(:); end
if isrow(XTest),  XTest  = XTest(:);  end
YTrain = categorical(D.Windows.Participant(isTrain), classes);
YTrain = YTrain(:);

%% Network: small 1D CNN
CNNlayers = [
    % input: 6 channels, fixed 200-sample windows, already normalized
    sequenceInputLayer(6, "MinLength", opts.GridSamples, "Normalization", "none")

    % block 1: 16 filters spanning 5 samples (50 ms)
    convolution1dLayer(5, 16, "Padding", "same")
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(2, "Stride", 2)          % 200 -> 100 samples

    % block 2: 32 filters
    convolution1dLayer(5, 32, "Padding", "same")
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(2, "Stride", 2)          % 100 -> 50 samples

    % block 3: 64 filters
    convolution1dLayer(5, 64, "Padding", "same")
    batchNormalizationLayer
    reluLayer

    % average over time -> one 64-value summary per window
    globalAveragePooling1dLayer

    % one output per participant, softmax, cross-entropy loss
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer];

if showTrainingPlot, plotSetting = "training-progress"; else, plotSetting = "none"; end
NNoptions = trainingOptions("adam", ...
    "InitialLearnRate", 1e-3, ...
    "MaxEpochs", 30, ...
    "MiniBatchSize", 32, ...
    "Shuffle", "every-epoch", ...
    "ExecutionEnvironment", "cpu", ...   % CPU keeps runs repeatable with rng
    "Plots", plotSetting, ...
    "Verbose", false);

%% Train and predict
% No validation data here: the held-out test recordings must not steer
% training. To monitor overfitting, move whole training recordings into a
% validation set and pass them with "ValidationData".
trainedNN = trainNetwork(XTrain, YTrain, CNNlayers, NNoptions);
predictedWindows = classify(trainedNN, XTest);

%% Evaluate (same three results for every model)
resultsCNN   = gaitEvaluate("1D CNN", D.Windows(isTest, :), predictedWindows, classes);
trialResults = resultsCNN.TrialTable(:, ["TrialID","TrueParticipant","PredictedParticipant","NumWindows"]);
