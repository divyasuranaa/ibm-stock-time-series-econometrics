%% Problem 3: HAR Rolling Forecast of IBM Daily Price Spread
% BMAN 71122 | Year 2025-2026
% NOTE: Place ibm_bloomberg_csv.xlsx and dmtest_modified_v2.m in your
%       MATLAB working directory before running.

clc; clearvars; close all;

%% 1. File Paths
base     = pwd;
fig_path = fullfile(base, 'outputs', 'figures', 'problem3');
res_path = fullfile(base, 'outputs', 'tables', 'problem3');
if ~exist(fig_path,'dir'); mkdir(fig_path); end
if ~exist(res_path,'dir'); mkdir(res_path); end

%% 2. Load Data
%% Load IBM data from repository data/raw folder
project_root = fileparts(fileparts(mfilename('fullpath')));
data_file = fullfile(project_root, 'data', 'raw', 'ibm_bloomberg_csv.csv');
if ~isfile(data_file)
    error(['Raw IBM Bloomberg CSV not found. Place ibm_bloomberg_csv.csv in data/raw/. ' ...
           'The raw data file is not included publicly due to data licensing restrictions.']);
end
data = readtable(data_file);
if ~isdatetime(data.Date)
    try
        data.Date = datetime(data.Date, 'InputFormat', 'dd/MM/yyyy');
    catch
        data.Date = datetime(data.Date);
    end
end
data = sortrows(data, 'Date');

% Extract prices — no NaNs in any column so no filtering needed
PH    = data.PX_HIGH;    % daily high price
PL    = data.PX_LOW;     % daily low price
dates = data.Date;       % 3775 x 1

fprintf('Data loaded: %d rows | %s to %s\n', length(dates), ...
    datestr(dates(1),'dd-mmm-yyyy'), datestr(dates(end),'dd-mmm-yyyy'));

%% 3. Compute Daily Price Spread
% Spread_t = log(High_t) - log(Low_t)
% This is Parkinson's range-based volatility proxy.
% Use spread(2:end) to align dates with log returns (same as Problem 2).
Spread_all = log(PH) - log(PL);   % 3775 x 1
Spread     = Spread_all(2:end);    % 3774 x 1  (aligned with return dates)
SpDates    = dates(2:end);         % 3774 x 1
T          = length(Spread);       % 3774

fprintf('Spread computed: %d observations | %s to %s\n', T, ...
    datestr(SpDates(1),'dd-mmm-yyyy'), datestr(SpDates(end),'dd-mmm-yyyy'));

%% 4. In-Sample / Out-of-Sample Split
% Identical to Problem 2: IS = 2010-01-04 to 2019-12-31 (2516 obs)
%                         OS = 2020-01-02 to 2024-12-31 (1258 obs)
IS        = 2516;
Sp_IS     = Spread(1:IS);
Sp_OS     = Spread(IS+1:end);
T_OS      = length(Sp_OS);          % 1258
Dates_OS  = SpDates(IS+1:end);

fprintf('In-sample  : %d obs | %s to %s\n', IS, ...
    datestr(SpDates(1),'dd-mmm-yyyy'), datestr(SpDates(IS),'dd-mmm-yyyy'));
fprintf('Out-sample : %d obs | %s to %s\n\n', T_OS, ...
    datestr(Dates_OS(1),'dd-mmm-yyyy'), datestr(Dates_OS(end),'dd-mmm-yyyy'));

%% 5. Descriptive Analysis of the Spread
logSp = log(Spread);   % log-spread used for HAR model

fprintf('=== Spread Descriptive Statistics ===\n');
fprintf('Mean spread    : %.6f\n', mean(Spread));
fprintf('Std spread     : %.6f\n', std(Spread));
fprintf('Min spread     : %.6f\n', min(Spread));
fprintf('Max spread     : %.6f\n', max(Spread));
fprintf('Mean log-spread: %.6f\n', mean(logSp));
fprintf('Std log-spread : %.6f\n\n', std(logSp));

% ADF test for stationarity of log-spread
[h_adf, p_adf, stat_adf, ~, reg_adf] = adftest(logSp, 'model', 'ARD', 'lags', 0:20);
[~, opt_lag_idx] = min([reg_adf.BIC]);
opt_lag = opt_lag_idx - 1;
fprintf('ADF test on log-spread (opt lag = %d): stat = %.4f | p = %.4f | reject = %d\n\n', ...
    opt_lag, stat_adf(opt_lag_idx), p_adf(opt_lag_idx), h_adf(opt_lag_idx));

%% 6. In-Sample HAR Model Estimation
% HAR model (Corsi, 2009) on log-spread following Lab 9:
%   log(S_t) = w + b_d*log(S_{t-1}) + b_w*logS_w_{t-1} + b_m*logS_m_{t-1} + e_t
% Daily component  : log(S_{t-1})
% Weekly component : 5-day trailing MA of log-spread
% Monthly component: 22-day trailing MA of log-spread
% Estimated by OLS via fitlm (Lab 9 approach)

logSp_IS = log(Sp_IS);

% Build HAR regressors on in-sample
Xd_IS = logSp_IS;
Xw_IS = movmean(logSp_IS, [4  0]);   % 5-day trailing MA
Xm_IS = movmean(logSp_IS, [21 0]);   % 22-day trailing MA
X_IS  = [Xd_IS Xw_IS Xm_IS];

% Lagged X and current Y (Lab 9: XT = X(1:end-1), YT = Y(2:end))
XT_IS = X_IS(1:end-1, :);
YT_IS = logSp_IS(2:end);

HAR_IS = fitlm(XT_IS, YT_IS);
fprintf('=== In-Sample HAR Model ===\n');
disp(HAR_IS);

% Extract and display parameter estimates
bhat_IS   = HAR_IS.Coefficients.Estimate;
bnames    = {'Intercept','beta_d','beta_w','beta_m'};
fprintf('In-sample HAR parameter estimates:\n');
for i = 1:4
    fprintf('  %s = %.4f (SE = %.4f, t = %.4f, p = %.4f)\n', ...
        bnames{i}, ...
        HAR_IS.Coefficients.Estimate(i), ...
        HAR_IS.Coefficients.SE(i), ...
        HAR_IS.Coefficients.tStat(i), ...
        HAR_IS.Coefficients.pValue(i));
end
fprintf('  In-sample R² = %.4f\n\n', HAR_IS.Rsquared.Ordinary);

% Save in-sample results table
IS_table = HAR_IS.Coefficients;
writetable(IS_table, fullfile(res_path,'Table_1_HAR_InSample.csv'), 'WriteRowNames', true);

%% 7. Rolling Window Forecasting — HAR and AR(1)
% Following Lab 9 exactly:
%   - Rolling window of W=250 days
%   - Re-estimate both HAR and AR(1) at each step
%   - Forecast under log-normality: exp(f + MSE/2)
%   - Store true spread and both forecasts

W          = 250;    % rolling window size
Sp_fcast   = zeros(T_OS, 3);   % col1=true, col2=HAR, col3=AR1

fprintf('Computing rolling window forecasts (%d steps)...\n', T_OS);

for t = 1:T_OS
    % Rolling window indices
    win_start  = (IS - W + 1) + (t - 1);
    win_end    = IS + (t - 1);
    logSp_win  = log(Spread(win_start:win_end));   % W x 1 log-spread window

    % --- HAR forecast (Lab 9 approach) ---
    Xd_w = logSp_win;
    Xw_w = movmean(logSp_win, [4  0]);
    Xm_w = movmean(logSp_win, [21 0]);
    X_w  = [Xd_w Xw_w Xm_w];

    XT_w = X_w(1:end-1, :);      % lagged regressors
    YT_w = logSp_win(2:end);     % current log-spread

    reg_HAR  = fitlm(XT_w, YT_w);
    bhat_HAR = reg_HAR.Coefficients.Estimate;
    XF_HAR   = [1, X_w(end, :)];                    % forecast regressor
    fHAR     = XF_HAR * bhat_HAR;                   % log-spread forecast
    % Transform back under log-normality (Lab 9: exp(f + MSE/2))
    Sp_fcast(t, 2) = exp(fHAR + reg_HAR.MSE / 2);

    % --- AR(1) forecast (benchmark) ---
    Y_ar  = logSp_win(2:end);
    X_ar  = [ones(W-1,1), logSp_win(1:end-1)];
    beta_ar = X_ar \ Y_ar;
    fAR1    = [1, logSp_win(end)] * beta_ar;
    Sp_fcast(t, 3) = exp(fAR1);   % AR(1): no bias correction needed

    % --- True spread value ---
    Sp_fcast(t, 1) = Sp_OS(t);

    if mod(t, 200) == 0
        fprintf('  %d / %d\n', t, T_OS);
    end
end

fprintf('Done.\n\n');

%% 8. Forecast Evaluation — Loss Functions
% Following Lab 9 exactly:
%   MSPE  = mean( (forecast - true)^2 )
%   QLIKE = mean( f/y - log(f/y) - 1 )

true_val  = Sp_fcast(:, 1);
fcast_HAR = Sp_fcast(:, 2);
fcast_AR1 = Sp_fcast(:, 3);

% MSPE
L_mspe_HAR = (fcast_HAR - true_val).^2;
L_mspe_AR1 = (fcast_AR1 - true_val).^2;
MSPE_HAR   = mean(L_mspe_HAR);
MSPE_AR1   = mean(L_mspe_AR1);

% MAPE (Mean Absolute Prediction Error)
L_mape_HAR = abs(fcast_HAR - true_val);
L_mape_AR1 = abs(fcast_AR1 - true_val);
MAPE_HAR   = mean(L_mape_HAR);
MAPE_AR1   = mean(L_mape_AR1);

% QLIKE
ratio_HAR   = fcast_HAR ./ true_val;
ratio_AR1   = fcast_AR1 ./ true_val;
L_qlike_HAR = ratio_HAR - log(ratio_HAR) - 1;
L_qlike_AR1 = ratio_AR1 - log(ratio_AR1) - 1;
QLIKE_HAR   = mean(L_qlike_HAR);
QLIKE_AR1   = mean(L_qlike_AR1);

fprintf('=== Forecast Accuracy ===\n');
fprintf('         MSPE        MAPE        QLIKE\n');
fprintf('HAR    %.6f    %.6f    %.6f\n', MSPE_HAR, MAPE_HAR, QLIKE_HAR);
fprintf('AR(1)  %.6f    %.6f    %.6f\n', MSPE_AR1, MAPE_AR1, QLIKE_AR1);
fprintf('\n');

% Save Table 2
T2 = table({'HAR';'AR(1)'}, [MSPE_HAR;MSPE_AR1], [MAPE_HAR;MAPE_AR1], ...
    [QLIKE_HAR;QLIKE_AR1], ...
    'VariableNames', {'Model','MSPE','MAPE','QLIKE'});
fprintf('Table 2: Forecast Accuracy\n');
disp(T2);
writetable(T2, fullfile(res_path,'Table_2_Forecast_Accuracy.csv'));

%% 9. DM Test
% Following Lab 9: dmtest_modified_v2(loss1, loss2, h=1)
% H0: equal forecast accuracy
% Positive DM: model 1 (HAR) has higher loss than model 2 (AR1) — i.e. AR1 better
% Negative DM: HAR has lower loss — i.e. HAR better

[DM_mspe,  pDM_mspe]  = dmtest_modified_v2(L_mspe_HAR,  L_mspe_AR1,  1);
[DM_qlike, pDM_qlike] = dmtest_modified_v2(L_qlike_HAR, L_qlike_AR1, 1);

fprintf('=== DM Test Results ===\n');
fprintf('MSPE:  DM = %.4f | p = %.4f\n', DM_mspe,  pDM_mspe);
fprintf('QLIKE: DM = %.4f | p = %.4f\n\n', DM_qlike, pDM_qlike);

% Build and display Table 3
Test       = {'DM test (MSPE)'; 'DM test (QLIKE)'};
DM_stat    = round([DM_mspe; DM_qlike], 4);
p_val      = round([pDM_mspe; pDM_qlike], 4);
Reject     = strings(2,1);
for i = 1:2
    if p_val(i) < 0.05; Reject(i) = 'Yes'; else; Reject(i) = 'No'; end
end
T3 = table(Test, DM_stat, p_val, Reject, ...
    'VariableNames', {'Test','DM_Statistic','p_value','Reject_H0_5pct'});
fprintf('Table 3: DM Test — HAR vs AR(1)\n');
disp(T3);
writetable(T3, fullfile(res_path,'Table_3_DM_Test.csv'));

%% 10. Figures

C_blue  = [0.00 0.45 0.70];
C_red   = [0.85 0.33 0.10];
C_green = [0.47 0.67 0.19];

% Figure 1: Daily Spread Time Series
figure('Position',[100 100 1000 400]);
plot(SpDates, Spread, 'b-', 'LineWidth', 0.6);
xline(SpDates(IS), '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.2);
xlabel('Date'); ylabel('Spread');
title('Figure 1: IBM Daily Price Spread = log(High) - log(Low) (2010-2024)', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_1_Spread_TimeSeries.png'));

% Figure 2: Log-Spread ACF (long memory check — Lab 9 style)
figure('Position',[100 100 900 450]);
autocorr(log(Sp_IS), 'NumLags', 100);
title('Figure 2: ACF of Log-Spread - In-Sample (2010-2019)', ...
    'FontSize', 12, 'FontWeight', 'bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_2_LogSpread_ACF.png'));

% Figure 3: Histogram of log-spread vs normal
figure('Position',[100 100 700 500]);
histfit(log(Sp_IS));
xlabel('Log-Spread'); ylabel('Frequency');
title('Figure 3: Histogram of Log-Spread with Normal Fit - In-Sample', ...
    'FontSize', 12, 'FontWeight', 'bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_3_LogSpread_Histogram.png'));

% Figure 4: True spread vs HAR and AR(1) forecasts (out-of-sample)
figure('Position',[100 100 1000 450]);
plot(Dates_OS, true_val,  'k-',  'LineWidth', 0.8); hold on;
plot(Dates_OS, fcast_HAR, 'b-',  'LineWidth', 1.0);
plot(Dates_OS, fcast_AR1, 'r--', 'LineWidth', 1.0);
hold off; grid on; box on;
title('Figure 4: True Spread vs Forecasts - Out-of-Sample (2020-2024)', ...
    'FontSize', 12, 'FontWeight', 'bold');
xlabel('Date'); ylabel('Spread');
legend({'True Spread','HAR Forecast','AR(1) Forecast'}, 'Location','best','FontSize',10);
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_4_Forecasts_vs_True.png'));

% Figure 5: Cumulative MSPE difference (HAR minus AR1)
% Negative means HAR accumulates less error — HAR better
cum_mspe_diff = cumsum(L_mspe_HAR - L_mspe_AR1);
figure('Position',[100 100 1000 400]);
plot(Dates_OS, cum_mspe_diff, 'b-', 'LineWidth', 1.4);
yline(0, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
xlabel('Date'); ylabel('Cumulative MSPE Difference');
title('Figure 5: Cumulative MSPE Difference (HAR minus AR(1))', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_5_Cumulative_MSPE_Diff.png'));

% Figure 6: Cumulative QLIKE difference
cum_qlike_diff = cumsum(L_qlike_HAR - L_qlike_AR1);
figure('Position',[100 100 1000 400]);
plot(Dates_OS, cum_qlike_diff, 'r-', 'LineWidth', 1.4);
yline(0, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
xlabel('Date'); ylabel('Cumulative QLIKE Difference');
title('Figure 6: Cumulative QLIKE Difference (HAR minus AR(1))', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_6_Cumulative_QLIKE_Diff.png'));

% Figure 7: Rolling 60-day MSPE ratio (HAR/AR1) — <1 means HAR better
W_roll   = 60;
N_roll   = T_OS;
roll_rat = NaN(N_roll, 1);
for t = W_roll:N_roll
    roll_rat(t) = mean(L_mspe_HAR(t-W_roll+1:t)) / ...
                  mean(L_mspe_AR1(t-W_roll+1:t));
end
figure('Position',[100 100 1000 400]);
plot(Dates_OS, roll_rat, 'b-', 'LineWidth', 1.2);
yline(1, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
xlabel('Date'); ylabel('MSPE Ratio (HAR / AR(1))');
title('Figure 7: Rolling 60-Day MSPE Ratio (HAR vs AR(1)) - Values Below 1 Favour HAR', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_7_Rolling_MSPE_Ratio.png'));

% Figure 8: Forecast Errors over time
err_HAR = true_val - fcast_HAR;
err_AR1 = true_val - fcast_AR1;

figure('Position',[100 100 1000 550]);
subplot(2,1,1);
plot(Dates_OS, err_HAR, 'b-', 'LineWidth', 0.5);
yline(0, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
xlabel('Date'); ylabel('Forecast Error');
title('Figure 8a: HAR Forecast Errors (2020-2024)', 'FontSize', 11, 'FontWeight', 'bold');
grid on;
subplot(2,1,2);
plot(Dates_OS, err_AR1, 'r-', 'LineWidth', 0.5);
yline(0, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0);
xlabel('Date'); ylabel('Forecast Error');
title('Figure 8b: AR(1) Forecast Errors (2020-2024)', 'FontSize', 11, 'FontWeight', 'bold');
grid on;
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_8_Forecast_Errors.png'));

% Figure 9: Loss Function Comparison Bar Chart
figure('Position',[100 100 700 450]);
loss_vals = [MSPE_HAR, MSPE_AR1; MAPE_HAR, MAPE_AR1; QLIKE_HAR, QLIKE_AR1];
b = bar(loss_vals, 'grouped');
b(1).FaceColor = C_blue;
b(2).FaceColor = C_red;
set(gca, 'XTickLabel', {'MSPE','MAPE','QLIKE'});
xlabel('Loss Function'); ylabel('Loss Value');
title('Figure 9: Loss Function Comparison - HAR vs AR(1)', 'FontSize', 12, 'FontWeight', 'bold');
legend({'HAR','AR(1)'}, 'Location', 'northeast', 'FontSize', 10);
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_9_Loss_Comparison.png'));

fprintf('\nProblem 3 complete.\nFigures saved to: %s\nTables  saved to: %s\n', ...
    fig_path, res_path);
