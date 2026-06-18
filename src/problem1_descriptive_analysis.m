%% Problem 1: Descriptive Analysis of IBM Log Returns
% BMAN 71122 | Year 2025-2026
% NOTE: Place ibm_bloomberg_csv.xlsx in your MATLAB working directory.

clc; clearvars; close all;

%% 1. File Paths
base     = pwd;
fig_path = fullfile(base, 'outputs', 'figures', 'problem1');
res_path = fullfile(base, 'outputs', 'tables', 'problem1');
if ~exist(fig_path,'dir'); mkdir(fig_path); end
if ~exist(res_path,'dir'); mkdir(res_path); end

%% 2. Load Data and Compute Log Returns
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
P     = data.PX_LAST;
dates = data.Date;
valid = ~isnan(P);
P     = P(valid);
dates = dates(valid);

% Daily log returns: r_t = log(P_t) - log(P_{t-1})
r      = diff(log(P));       % 3774 x 1
rdates = dates(2:end);
T      = length(r);

fprintf('IBM Log Returns: %d observations | %s to %s\n\n', T, ...
    datestr(rdates(1),'dd-mmm-yyyy'), datestr(rdates(end),'dd-mmm-yyyy'));

%% 3. Descriptive Statistics
r_mean  = mean(r);
r_med   = median(r);
r_std   = std(r);
r_var   = var(r);
r_min   = min(r);
r_max   = max(r);
r_skew  = skewness(r);
r_kurt  = kurtosis(r);
r_exkurt = r_kurt - 3;

fprintf('=== Descriptive Statistics ===\n');
fprintf('Observations    : %d\n',   T);
fprintf('Mean            : %.6f\n', r_mean);
fprintf('Median          : %.6f\n', r_med);
fprintf('Std Dev         : %.6f\n', r_std);
fprintf('Variance        : %.6f\n', r_var);
fprintf('Minimum         : %.6f\n', r_min);
fprintf('Maximum         : %.6f\n', r_max);
fprintf('Skewness        : %.6f\n', r_skew);
fprintf('Kurtosis        : %.6f\n', r_kurt);
fprintf('Excess Kurtosis : %.6f\n\n', r_exkurt);

% Table 1: Descriptive Statistics
T1 = table(...
    {'Mean';'Median';'Std Dev';'Variance';'Min';'Max'; ...
     'Skewness';'Kurtosis';'Excess Kurtosis'}, ...
    round([r_mean;r_med;r_std;r_var;r_min;r_max; ...
           r_skew;r_kurt;r_exkurt], 6), ...
    'VariableNames', {'Statistic','Value'});
fprintf('Table 1: Descriptive Statistics\n');
disp(T1);
writetable(T1, fullfile(res_path,'Table_1_Descriptive_Stats.csv'));

%% 4. Question (i): Stationarity
% Test BOTH the price level (expected non-stationary) and returns (expected stationary)
% This motivates the use of log differences and confirms correct transformation.
%
% ADF test (Lab 3): H0 = unit root, H1 = stationary
% BIC-optimal lag selection, model = 'ARD' (includes drift)
%
% KPSS test: H0 = stationary, H1 = unit root
% Complementary to ADF — both rejecting/accepting gives stronger evidence

% --- ADF on log price ---
[h_adf_p, p_adf_p, stat_adf_p, ~, reg_adf_p] = adftest(log(P), 'model','ARD','lags',0:20);
[~, opt_p] = min([reg_adf_p.BIC]);

% --- ADF on returns ---
[h_adf_r, p_adf_r, stat_adf_r, ~, reg_adf_r] = adftest(r, 'model','ARD','lags',0:20);
[~, opt_r] = min([reg_adf_r.BIC]);

% --- KPSS on returns ---
[h_kpss, p_kpss, stat_kpss] = kpsstest(r, 'lags', 0:20);
[~, opt_kpss] = min(stat_kpss);   % KPSS: use smallest stat (most conservative)

fprintf('=== (i) Stationarity Tests ===\n');
fprintf('ADF on log price: stat=%.4f | p=%.4f | opt_lag=%d | reject=%d\n', ...
    stat_adf_p(opt_p), p_adf_p(opt_p), opt_p-1, h_adf_p(opt_p));
fprintf('ADF on returns : stat=%.4f | p=%.4f | opt_lag=%d | reject=%d\n', ...
    stat_adf_r(opt_r), p_adf_r(opt_r), opt_r-1, h_adf_r(opt_r));
fprintf('KPSS on returns: stat=%.4f | p=%.4f | reject=%d\n\n', ...
    stat_kpss(opt_kpss), p_kpss(opt_kpss), h_kpss(opt_kpss));

% Table 2: Stationarity Tests
T2 = table(...
    {'ADF — log price (H0: unit root)'; ...
     'ADF — log returns (H0: unit root)'; ...
     'KPSS — log returns (H0: stationary)'}, ...
    round([stat_adf_p(opt_p); stat_adf_r(opt_r); stat_kpss(opt_kpss)], 4), ...
    round([p_adf_p(opt_p);    p_adf_r(opt_r);    p_kpss(opt_kpss)],    4), ...
    [h_adf_p(opt_p); h_adf_r(opt_r); h_kpss(opt_kpss)], ...
    'VariableNames', {'Test','Statistic','p_value','Reject_H0'});
fprintf('Table 2: Stationarity Tests\n');
disp(T2);
writetable(T2, fullfile(res_path,'Table_2_Stationarity.csv'));

%% 5. Questions (ii) & (iii): Normality, Skewness, and Heavy Tails
% Jarque-Bera test (Lab 2): H0 = Gaussian (zero skewness, zero excess kurtosis)
% Skewness < 0: left-skewed (more large negative returns)
% Excess kurtosis > 0: heavy tails (more extreme returns than normal)
[jb_h, jb_p, jb_stat] = jbtest(r);

fprintf('=== (ii)/(iii) Normality, Skewness, Heavy Tails ===\n');
fprintf('Jarque-Bera stat : %.4f\n', jb_stat);
fprintf('p-value          : %.4f\n', jb_p);
fprintf('Reject Gaussian  : %d\n',   jb_h);
fprintf('Skewness         : %.4f\n', r_skew);
fprintf('Excess Kurtosis  : %.4f\n\n', r_exkurt);

%% 6. Question (iv): White Noise — Ljung-Box Test (Lab 1 approach)
% H0: returns are white noise (no serial correlation up to lag h)
% Q_h = n(n+2) * sum_{j=1}^{h} rho_j^2/(n-j) ~ chi^2(h)
% Test lags 1 to 20
[lb_h, lb_p, lb_Q] = lbqtest(r, 'Lags', 1:20);

fprintf('=== (iv) Ljung-Box White Noise Test ===\n');
LB_table = table((1:20)', lb_h', round(lb_p',4), round(lb_Q',4), ...
    'VariableNames', {'Lag','Reject_H0','p_value','Q_stat'});
disp(LB_table);
writetable(LB_table, fullfile(res_path,'Table_3_LjungBox_Returns.csv'));

%% 7. Question (v): Independence — ARCH-LM and LB on Squared Returns
% Returns may be uncorrelated but not independent due to volatility clustering.
% ARCH-LM test (Lab 7): formal test for ARCH effects in squared returns
% H0: no ARCH effects (returns are serially independent in second moments)
% LB on r^2: complementary visual and formal check

[arch_h, arch_p, arch_stat] = archtest(r, 'Lags', 1:10);

fprintf('=== (v) ARCH-LM Independence Test ===\n');
ARCH_table = table((1:10)', arch_h', round(arch_p',4), round(arch_stat',4), ...
    'VariableNames', {'Lag','Reject_H0','p_value','LM_stat'});
disp(ARCH_table);
writetable(ARCH_table, fullfile(res_path,'Table_4_ARCH_LM.csv'));

% Ljung-Box on squared returns
[lb_sq_h, lb_sq_p, lb_sq_Q] = lbqtest(r.^2, 'Lags', 1:20);
fprintf('=== (v) Ljung-Box on Squared Returns (r^2) ===\n');
LB_sq_table = table((1:20)', lb_sq_h', round(lb_sq_p',4), round(lb_sq_Q',4), ...
    'VariableNames', {'Lag','Reject_H0','p_value','Q_stat'});
disp(LB_sq_table);
writetable(LB_sq_table, fullfile(res_path,'Table_4b_LjungBox_Squared.csv'));
fprintf('\n');

%% 8. Clean Summary Table (no NaN)
fprintf('=== Table 5: Summary of All Statistical Tests ===\n');

% Panel A: Hypothesis tests only (with p-values and decisions)
Test_names = {...
    '(i)  ADF — log price (H0: unit root)'; ...
    '(i)  ADF — returns (H0: unit root)'; ...
    '(i)  KPSS — returns (H0: stationary)'; ...
    '(ii) Jarque-Bera (H0: Gaussian)'; ...
    '(iv) LB on r, lag 5'; ...
    '(iv) LB on r, lag 10'; ...
    '(iv) LB on r, lag 20'; ...
    '(v)  ARCH-LM, lag 1'; ...
    '(v)  ARCH-LM, lag 5'; ...
    '(v)  LB on r^2, lag 10'};

Stats_v = [stat_adf_p(opt_p); stat_adf_r(opt_r); stat_kpss(opt_kpss); jb_stat; ...
           lb_Q(5); lb_Q(10); lb_Q(20); ...
           arch_stat(1); arch_stat(5); lb_sq_Q(10)];

Pvals_v = [p_adf_p(opt_p); p_adf_r(opt_r); p_kpss(opt_kpss); jb_p; ...
           lb_p(5); lb_p(10); lb_p(20); ...
           arch_p(1); arch_p(5); lb_sq_p(10)];

Decides_v = [h_adf_p(opt_p); h_adf_r(opt_r); h_kpss(opt_kpss); jb_h; ...
             lb_h(5); lb_h(10); lb_h(20); ...
             arch_h(1); arch_h(5); lb_sq_h(10)];

Reject_str = strings(length(Decides_v),1);
for i = 1:length(Decides_v)
    if Decides_v(i) == 1; Reject_str(i) = 'Yes'; else; Reject_str(i) = 'No'; end
end

T5 = table(Test_names, round(Stats_v,4), round(Pvals_v,4), Reject_str, ...
    'VariableNames', {'Test','Statistic','p_value','Reject_H0'});
fprintf('Table 5: Summary of Statistical Tests\n');
disp(T5);
writetable(T5, fullfile(res_path,'Table_5_Summary.csv'));

%% 9. Figures

C_blue = [0.00 0.45 0.70];
C_red  = [0.85 0.33 0.10];

% Figure 1: IBM Closing Price
figure('Position',[100 100 1000 400]);
plot(dates, P, 'k-', 'LineWidth', 0.8);
xlabel('Date'); ylabel('Price (USD)');
title('Figure 1: IBM Daily Closing Price (2009-2024)', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_1_Closing_Price.png'));

% Figure 2: IBM Log Returns Time Series
figure('Position',[100 100 1000 400]);
plot(rdates, r, 'b-', 'LineWidth', 0.5);
yline(0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8);
xlabel('Date'); ylabel('Log Return');
title('Figure 2: IBM Daily Log Returns (2010-2024)', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_2_Returns_TimeSeries.png'));

% Figure 3: ACF and PACF of Returns (Lab 1 style)
figure('Position',[100 100 1000 450]);
subplot(1,2,1);
autocorr(r, 'NumLags', 20);
title('Figure 3a: ACF of IBM Log Returns', 'FontSize', 11, 'FontWeight', 'bold');
subplot(1,2,2);
parcorr(r, 'NumLags', 20);
title('Figure 3b: PACF of IBM Log Returns', 'FontSize', 11, 'FontWeight', 'bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_3_ACF_PACF.png'));

% Figure 4: Histogram vs Normal (Lab 2 style)
figure('Position',[100 100 700 500]);
histfit(r);
xlabel('Log Return'); ylabel('Frequency');
title('Figure 4: Histogram of IBM Log Returns with Normal Fit', ...
    'FontSize', 12, 'FontWeight', 'bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_4_Histogram.png'));

% Figure 5: QQ Plot (Lab 2 style)
figure('Position',[100 100 600 550]);
qqplot(r);
title('Figure 5: Q-Q Plot of IBM Log Returns vs Normal', ...
    'FontSize', 12, 'FontWeight', 'bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_5_QQPlot.png'));

% Figure 6: ACF of squared and absolute returns
figure('Position',[100 100 1000 450]);
subplot(1,2,1);
autocorr(r.^2, 'NumLags', 20);
title('Figure 6a: ACF of Squared Returns (r^2)', 'FontSize', 11, 'FontWeight', 'bold');
subplot(1,2,2);
autocorr(abs(r), 'NumLags', 20);
title('Figure 6b: ACF of Absolute Returns |r|', 'FontSize', 11, 'FontWeight', 'bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_6_ACF_Squared_Abs.png'));

% Figure 7: Squared returns time series (volatility clustering)
figure('Position',[100 100 1000 400]);
plot(rdates, r.^2, 'Color', C_red, 'LineWidth', 0.5);
xlabel('Date'); ylabel('Squared Log Return');
title('Figure 7: IBM Squared Log Returns - Volatility Clustering (2010-2024)', ...
    'FontSize', 12, 'FontWeight', 'bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_7_Squared_Returns.png'));

fprintf('\nProblem 1 complete.\nFigures saved to: %s\nTables  saved to: %s\n', ...
    fig_path, res_path);
