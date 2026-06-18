%% Problem 2: ARMA Rolling Trading Rule vs MA(5,20) Benchmark — IBM Stock
% BMAN 71122 | Year 2025-2026
% NOTE: Place ibm_bloomberg_csv.xlsx in your MATLAB working directory.
% All figures saved as PNG and tables as CSV in sub-folders automatically.

clc; clearvars; close all;

%% 1. File Paths
base     = pwd;
fig_path = fullfile(base, 'outputs', 'figures', 'problem2');
res_path = fullfile(base, 'outputs', 'tables', 'problem2');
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
data = sortrows(data, 'Date');           % sort ascending

% Extract close prices only; drop rows where PX_LAST is missing
% (do NOT use rmmissing on whole table — other columns may have NaNs
%  that would silently remove valid price observations)
P     = data.PX_LAST;
dates = data.Date;
valid = ~isnan(P);
P     = P(valid);
dates = dates(valid);

r      = diff(log(P));       % daily log returns
rdates = dates(2:end);
T      = length(r);          % 3774

fprintf('Data loaded: %d prices | %d log returns | %s to %s\n', ...
    length(P), T, datestr(dates(1),'dd-mmm-yyyy'), datestr(dates(end),'dd-mmm-yyyy'));

%% 3. In-Sample / Out-of-Sample Split
% In-sample  : 2010-01-04 to 2019-12-31 (2516 obs)
% Out-of-sample: 2020-01-02 to 2024-12-31 (1258 obs)
% Clean calendar decade boundary; post-2020 period includes COVID-19 and
% recovery, providing a demanding out-of-sample test environment.
IS        = 2516;
r_in      = r(1:IS);
r_out     = r(IS+1:end);
T_out     = length(r_out);       % 1258
dates_out = rdates(IS+1:end);

fprintf('In-sample  : %d obs | %s to %s\n', IS, ...
    datestr(rdates(1),'dd-mmm-yyyy'), datestr(rdates(IS),'dd-mmm-yyyy'));
fprintf('Out-sample : %d obs | %s to %s\n\n', T_out, ...
    datestr(dates_out(1),'dd-mmm-yyyy'), datestr(dates_out(end),'dd-mmm-yyyy'));

%% 4. ARMA Model Selection — Full AIC and BIC Grid (In-Sample)
% Exhaustive search ARMA(0,0) to ARMA(5,5) following Lab 2 and Lab 3.
% Both criteria reported; AIC selected for forecasting model (Lab 3).
fprintf('Running ARMA model selection (AIC and BIC grid)...\n');
AICmat = zeros(6,6);
BICmat = zeros(6,6);
warning('off','all');
for p = 0:5
    for q = 0:5
        try
            mdl             = arima(p, 0, q);
            estmdl          = estimate(mdl, r_in, 'Display', 'off');
            info            = summarize(estmdl);
            AICmat(p+1,q+1) = info.AIC;
            BICmat(p+1,q+1) = info.BIC;
        catch
            AICmat(p+1,q+1) = 1e10;
            BICmat(p+1,q+1) = 1e10;
        end
    end
end
warning('on','all');

[pind_a, qind_a] = find(AICmat == min(AICmat,[],'all'), 1, 'first');
best_p     = pind_a - 1;
best_q     = qind_a - 1;
[pind_b, qind_b] = find(BICmat == min(BICmat,[],'all'), 1, 'first');
best_p_bic = pind_b - 1;
best_q_bic = qind_b - 1;

fprintf('AIC-optimal: ARMA(%d,%d) | BIC-optimal: ARMA(%d,%d)\n\n', ...
    best_p, best_q, best_p_bic, best_q_bic);

% Table 1a: Full AIC grid
T1a = array2table(round(AICmat,2), ...
    'RowNames',      {'p=0','p=1','p=2','p=3','p=4','p=5'}, ...
    'VariableNames', {'q=0','q=1','q=2','q=3','q=4','q=5'});
fprintf('Table 1a: AIC Values — ARMA(p,q) In-Sample\n'); disp(T1a);
writetable(T1a, fullfile(res_path,'Table_1a_AIC.csv'), 'WriteRowNames', true);

% Table 1b: Full BIC grid
T1b = array2table(round(BICmat,2), ...
    'RowNames',      {'p=0','p=1','p=2','p=3','p=4','p=5'}, ...
    'VariableNames', {'q=0','q=1','q=2','q=3','q=4','q=5'});
fprintf('Table 1b: BIC Values — ARMA(p,q) In-Sample\n'); disp(T1b);
writetable(T1b, fullfile(res_path,'Table_1b_BIC.csv'), 'WriteRowNames', true);

%% 5. Estimate Optimal ARMA Model and Run Diagnostics (Lab 2)
OptMdl = arima(best_p, 0, best_q);
OptMdl = estimate(OptMdl, r_in, 'Display', 'off');
fprintf('ARMA(%d,%d) parameter summary:\n', best_p, best_q);
summarize(OptMdl);

% Infer residuals (Lab 2: infer function)
[E, V] = infer(OptMdl, r_in);
Z      = E ./ sqrt(V);   % standardised residuals

% Ljung-Box test on residuals with correct DoF = lags - p - q (Lab 2)
lag_range = (best_p+best_q+1 : best_p+best_q+10)';
dof_range = (1:10)';
[lb_h, lb_pval] = lbqtest(E, 'Lags', lag_range, 'DOF', dof_range);
fprintf('\nTable 2: Ljung-Box Test on ARMA(%d,%d) Residuals\n', best_p, best_q);
T2_lb = table(lag_range, lb_h, round(lb_pval,4), ...
    'VariableNames', {'Lag','Reject_H0','p_value'});
disp(T2_lb);
writetable(T2_lb, fullfile(res_path,'Table_2_LjungBox_Residuals.csv'));

% Jarque-Bera test on standardised residuals (Lab 2)
[jb_h, jb_p] = jbtest(Z);
fprintf('Jarque-Bera test: h=%d | p=%.4f\n\n', jb_h, jb_p);

%% 6. Rolling Window ARMA Trading Rule
% Fixed model structure; rolling 250-day window (Lab 3 approach).
% signal_arma(t) is computed using data up to IS+t-1 and therefore
% correctly forecasts r_out(t). No further lag is applied.
% Syntax: forecast(OptMdl, 1, r_win) — positional, matching Lab 3.
W           = 250;
fcast_arma  = zeros(T_out,1);
signal_arma = zeros(T_out,1);
prev_sig    = 1;

fprintf('Computing ARMA(%d,%d) rolling forecasts (%d steps)...\n', ...
    best_p, best_q, T_out);
for t = 1:T_out
    win_start       = (IS - W + 1) + (t - 1);
    win_end         = IS + (t - 1);
    r_win           = r(win_start:win_end);
    try
        fcast_arma(t) = forecast(OptMdl, 1, r_win);
        s = sign(fcast_arma(t));
        if s == 0 || isnan(s); s = prev_sig; end
        signal_arma(t) = s;
        prev_sig       = s;
    catch
        signal_arma(t) = prev_sig;
    end
    if mod(t,200)==0; fprintf('  %d / %d\n', t, T_out); end
end
fprintf('Done.\n\n');

% Out-of-sample forecast accuracy metrics (Lab 3: MSPE and MAPE)
OS_MSPE = mean((fcast_arma - r_out).^2);
OS_MAPE = mean(abs(fcast_arma - r_out));

%% 7. MA(5,20) Benchmark — Taylor (2007) Ch 7.2.1
% Long when 5-day MA > 20-day MA; short otherwise.
% Computed on prices; signal at return-day k uses prices up to P(k),
% consistent with information available at the close of trading day k.
ma5  = movmean(P, [4  0]);   % 5-day trailing MA on prices
ma20 = movmean(P, [19 0]);   % 20-day trailing MA on prices

% Build signal over full return series (length T)
% Price index k in signal corresponds to return r(k) = log(P(k+1))-log(P(k))
signal_ma_full = ones(T,1);
for k = 1:T
    if k >= 20
        if ma5(k) > ma20(k); signal_ma_full(k) =  1;
        else;                  signal_ma_full(k) = -1;
        end
    elseif k > 1
        signal_ma_full(k) = signal_ma_full(k-1);
    end
end
signal_ma = signal_ma_full(IS+1:end);   % T_out x 1

%% 8. Strategy Returns and Transaction Costs
% signal_arma(t) and signal_ma(t) are correctly timed for r_out(t):
%   ARMA: uses info up to IS+t-1 to forecast r_out(t)
%   MA  : uses prices up to P(IS+t) = close of return-day IS+t
% No additional lag is needed. Ret = signal .* r_out directly.

cost        = 0.001;   % 10 bps per switch, one-way
sw_arma     = [0; abs(diff(signal_arma)) > 0];
sw_ma       = [0; abs(diff(signal_ma))   > 0];
N_tr_arma   = sum(sw_arma);
N_tr_ma     = sum(sw_ma);

ret_arma_gross = signal_arma .* r_out;
ret_ma_gross   = signal_ma   .* r_out;
ret_bh         = r_out;

ret_arma_net   = ret_arma_gross - cost .* sw_arma;
ret_ma_net     = ret_ma_gross   - cost .* sw_ma;
ret_bh_net     = ret_bh;

fprintf('Trades — ARMA: %d (TC=%.4f) | MA: %d (TC=%.4f)\n\n', ...
    N_tr_arma, N_tr_arma*cost, N_tr_ma, N_tr_ma*cost);

%% 9. Performance Metrics
[annA,volA,shA,cumA,ddA,hitA] = perf_stats(ret_arma_net, signal_arma, r_out);
[annM,volM,shM,cumM,ddM,hitM] = perf_stats(ret_ma_net,   signal_ma,   r_out);
[annB,volB,shB,cumB,ddB,~   ] = perf_stats(ret_bh_net,   [],          r_out);

Metric   = {'Annual Mean Return';'Annual Volatility';'Sharpe Ratio'; ...
            'Cumulative Net Return';'Maximum Drawdown'; ...
            'Number of Trades';'Total Transaction Cost';'Directional Accuracy'};
ARMA_col = [annA;volA;shA;cumA;ddA;N_tr_arma;N_tr_arma*cost;hitA];
MA_col   = [annM;volM;shM;cumM;ddM;N_tr_ma;  N_tr_ma*cost;  hitM];
BH_col   = [annB;volB;shB;cumB;ddB;NaN;0;NaN];

T3 = table(Metric, round(ARMA_col,4), round(MA_col,4), round(BH_col,4), ...
    'VariableNames', {'Metric','ARMA_Strategy','MA_5_20','Buy_and_Hold'});
fprintf('Table 3: Strategy Performance — After Transaction Costs\n'); disp(T3);
writetable(T3, fullfile(res_path,'Table_3_Performance.csv'));

%% 10. Statistical Tests
% (i) Directional hit ratio z-test: H0 = 50% (no predictability)
hit    = mean(sign(signal_arma) == sign(r_out));
z_hit  = (hit - 0.5) / sqrt(0.25 / T_out);
p_hit  = 2*(1 - normcdf(abs(z_hit)));

% (ii) DM-style test: ARMA forecast vs naive zero forecast
% Tests whether ARMA has lower MSE than predicting zero each day
lossdiff = (r_out - fcast_arma).^2 - r_out.^2;
dm_stat  = mean(lossdiff) / (std(lossdiff)/sqrt(T_out));
p_dm     = 2*(1 - tcdf(abs(dm_stat), T_out-1));

% (iii) Paired t-test: ARMA net returns vs MA net returns
[t_am, p_am] = mean_diff_ttest(ret_arma_net, ret_ma_net);

% (iv) Paired t-test: ARMA net returns vs buy-and-hold
[t_ab, p_ab] = mean_diff_ttest(ret_arma_net, ret_bh_net);

Test   = {'Directional hit ratio (H0: 50%)'; ...
          'DM test: ARMA vs zero forecast'; ...
          'Mean return: ARMA minus MA(5,20)'; ...
          'Mean return: ARMA minus Buy & Hold'};
Stats  = round([z_hit; dm_stat; t_am; t_ab], 4);
Pvals  = round([p_hit; p_dm;    p_am; p_ab], 4);
Reject = strings(4,1);
for i = 1:4
    if Pvals(i) < 0.05; Reject(i) = 'Yes'; else; Reject(i) = 'No'; end
end
T4 = table(Test, Stats, Pvals, Reject, ...
    'VariableNames', {'Test','Statistic','p_value','Reject_5pct'});
fprintf('Table 4: Statistical Tests\n'); disp(T4);
writetable(T4, fullfile(res_path,'Table_4_StatisticalTests.csv'));

% Table 5: Out-of-sample forecast accuracy (MSPE and MAPE — Lab 3)
T5 = table({sprintf('ARMA(%d,%d)',best_p,best_q)}, ...
    round(OS_MSPE,6), round(OS_MAPE,6), ...
    'VariableNames', {'Model','MSPE','MAPE'});
fprintf('Table 5: Out-of-Sample Forecast Accuracy\n'); disp(T5);
writetable(T5, fullfile(res_path,'Table_5_Forecast_Accuracy.csv'));

%% 11. Figures
C_blue  = [0.00 0.45 0.70];
C_red   = [0.85 0.33 0.10];
C_green = [0.47 0.67 0.19];

cum_arma_gross = cumsum(ret_arma_gross);
cum_ma_gross   = cumsum(ret_ma_gross);
cum_arma_net   = cumsum(ret_arma_net);
cum_ma_net     = cumsum(ret_ma_net);
cum_bh         = cumsum(ret_bh_net);

% Figure 1: IBM Close Price
figure('Position',[100 100 1000 400]);
plot(dates, P, 'k-', 'LineWidth',1);
xlabel('Date'); ylabel('Price (USD)');
title('Figure 1: IBM Daily Close Price (2009–2024)','FontSize',12,'FontWeight','bold');
grid on; set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_1_IBM_Close_Price.png'));

% Figure 2: Residual Diagnostics (Lab 2 — model validation)
figure('Position',[100 100 1200 450]);
subplot(1,3,1); autocorr(E,'NumLags',20);
title(sprintf('Figure 2a: Residual ACF — ARMA(%d,%d)',best_p,best_q),'FontSize',11);
subplot(1,3,2); qqplot(Z);
title('Figure 2b: QQ Plot — Standardised Residuals','FontSize',11);
subplot(1,3,3); histfit(Z);
title('Figure 2c: Histogram — Standardised Residuals','FontSize',11);
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_2_Residual_Diagnostics.png'));

% Figure 3: Cumulative Gross Returns (before TC) — shows raw strategy performance
figure('Position',[100 100 1000 500]);
plot(dates_out, cumsum(ret_bh),       'LineWidth',1.8,'Color',C_blue); hold on;
plot(dates_out, cum_arma_gross,       'LineWidth',1.8,'Color',C_red);
plot(dates_out, cum_ma_gross,         '--','LineWidth',1.8,'Color',C_green);
yline(0,':','Color',[0.5 0.5 0.5],'LineWidth',1.2); hold off;
grid on; box on;
title('Figure 3: Cumulative Log Returns — Before Transaction Costs (2020–2024)', ...
    'FontSize',13,'FontWeight','bold');
xlabel('Date','FontSize',11); ylabel('Cumulative Log Return','FontSize',11);
legend({'Buy & Hold',sprintf('ARMA(%d,%d)',best_p,best_q),'MA(5,20)'}, ...
    'Location','best','FontSize',10);
saveas(gcf, fullfile(fig_path,'Figure_3_Cumulative_Gross_Returns.png'));

% Figure 4: Cumulative Net Returns (after TC) — main performance figure
figure('Position',[100 100 1000 500]);
plot(dates_out, cum_bh,       'LineWidth',1.8,'Color',C_blue); hold on;
plot(dates_out, cum_arma_net, 'LineWidth',1.8,'Color',C_red);
plot(dates_out, cum_ma_net,   '--','LineWidth',1.8,'Color',C_green);
yline(0,':','Color',[0.5 0.5 0.5],'LineWidth',1.2); hold off;
grid on; box on;
title('Figure 4: Cumulative Net Log Returns — After Transaction Costs (2020–2024)', ...
    'FontSize',13,'FontWeight','bold');
xlabel('Date','FontSize',11); ylabel('Cumulative Net Log Return','FontSize',11);
legend({'Buy & Hold',sprintf('ARMA(%d,%d)',best_p,best_q),'MA(5,20)'}, ...
    'Location','best','FontSize',10);
saveas(gcf, fullfile(fig_path,'Figure_4_Cumulative_Net_Returns.png'));

% Figure 5: Drawdown from Running Peak
figure('Position',[100 100 1000 500]);
plot(dates_out, drawdown_series(cum_bh),       'LineWidth',1.6,'Color',C_blue); hold on;
plot(dates_out, drawdown_series(cum_arma_net), 'LineWidth',1.6,'Color',C_red);
plot(dates_out, drawdown_series(cum_ma_net),   '--','LineWidth',1.6,'Color',C_green);
hold off; grid on; box on;
title('Figure 5: Drawdown from Running Peak — All Strategies', ...
    'FontSize',13,'FontWeight','bold');
xlabel('Date','FontSize',11); ylabel('Drawdown','FontSize',11);
legend({'Buy & Hold',sprintf('ARMA(%d,%d)',best_p,best_q),'MA(5,20)'}, ...
    'Location','best','FontSize',10);
saveas(gcf, fullfile(fig_path,'Figure_5_Drawdown.png'));

% Figure 6: ARMA Forecast vs Realised Return (Scatter + OLS regression line)
figure('Position',[100 100 700 600]);
scatter(fcast_arma, r_out, 14, 'filled', 'MarkerFaceAlpha',0.4, ...
    'MarkerFaceColor',C_blue); hold on;
coef = polyfit(fcast_arma, r_out, 1);
xx   = linspace(min(fcast_arma), max(fcast_arma), 100);
plot(xx, polyval(coef,xx), 'r-', 'LineWidth',1.8);
xline(0,':','Color',[0.5 0.5 0.5],'LineWidth',1.1);
yline(0,':','Color',[0.5 0.5 0.5],'LineWidth',1.1);
hold off; grid on; box on;
title(sprintf('Figure 6: ARMA Forecast vs Realised Return\n(Hit Ratio = %.2f%% | p-value = %.4f)', ...
    100*hit, p_hit),'FontSize',12,'FontWeight','bold');
xlabel(sprintf('ARMA(%d,%d) One-Day-Ahead Forecast',best_p,best_q),'FontSize',11);
ylabel('Realised Log Return','FontSize',11);
saveas(gcf, fullfile(fig_path,'Figure_6_Forecast_vs_Realised.png'));

% Figure 7: Rolling 1-Year Sharpe Ratio (after TC)
W_s    = 252;
rs_bh  = rolling_sharpe(ret_bh_net,   W_s);
rs_arm = rolling_sharpe(ret_arma_net, W_s);
rs_ma  = rolling_sharpe(ret_ma_net,   W_s);
figure('Position',[100 100 1000 500]);
plot(dates_out, rs_bh,  'LineWidth',1.6,'Color',C_blue); hold on;
plot(dates_out, rs_arm, 'LineWidth',1.6,'Color',C_red);
plot(dates_out, rs_ma,  '--','LineWidth',1.6,'Color',C_green);
yline(0,':','Color',[0.5 0.5 0.5],'LineWidth',1.2); hold off;
grid on; box on;
title('Figure 7: Rolling One-Year Sharpe Ratio — After Transaction Costs', ...
    'FontSize',13,'FontWeight','bold');
xlabel('Date','FontSize',11); ylabel('Annualised Sharpe Ratio','FontSize',11);
legend({'Buy & Hold',sprintf('ARMA(%d,%d)',best_p,best_q),'MA(5,20)'}, ...
    'Location','best','FontSize',10);
saveas(gcf, fullfile(fig_path,'Figure_7_Rolling_Sharpe.png'));

% Figure 8: Cumulative Trades and Transaction Cost Drag
figure('Position',[100 100 1000 700]);
subplot(2,1,1);
plot(dates_out, cumsum(sw_arma), 'LineWidth',1.6,'Color',C_red); hold on;
plot(dates_out, cumsum(sw_ma),   '--','LineWidth',1.6,'Color',C_green);
hold off; grid on; box on;
title('Figure 8a: Cumulative Number of Trades','FontSize',12,'FontWeight','bold');
ylabel('Number of Trades','FontSize',11);
legend({sprintf('ARMA(%d,%d)',best_p,best_q),'MA(5,20)'},'Location','best','FontSize',10);
subplot(2,1,2);
plot(dates_out, cumsum(cost.*sw_arma), 'LineWidth',1.6,'Color',C_red); hold on;
plot(dates_out, cumsum(cost.*sw_ma),   '--','LineWidth',1.6,'Color',C_green);
hold off; grid on; box on;
title('Figure 8b: Cumulative Transaction Cost Drag','FontSize',12,'FontWeight','bold');
xlabel('Date','FontSize',11);
ylabel('Cumulative Cost (log-return units)','FontSize',11);
legend({sprintf('ARMA(%d,%d)',best_p,best_q),'MA(5,20)'},'Location','best','FontSize',10);
sgtitle('Figure 8: Turnover and Transaction Cost Drag', ...
    'FontSize',13,'FontWeight','bold');
set(gcf,'color','w');
saveas(gcf, fullfile(fig_path,'Figure_8_Turnover_and_Costs.png'));

fprintf('\nProblem 2 complete.\nFigures saved to : %s\nTables  saved to : %s\n', ...
    fig_path, res_path);

%% ============================================================
%  Helper Functions
%% ============================================================

function [ann, vol, sh, cumret, mdd, hit] = perf_stats(x, signal, r_out)
% Returns annualised performance metrics for a daily return series x.
    ann    = mean(x) * 252;
    vol    = std(x)  * sqrt(252);
    sh     = ann / vol;
    cumret = sum(x);
    mdd    = max(cummax(cumsum(x)) - cumsum(x));
    if isempty(signal)
        hit = NaN;
    else
        hit = mean(sign(signal) == sign(r_out));
    end
end

function [t_stat, p_val] = mean_diff_ttest(a, b)
% Paired t-test on the difference in daily returns.
    d      = a - b;
    t_stat = mean(d) / (std(d) / sqrt(length(d)));
    p_val  = 2*(1 - tcdf(abs(t_stat), length(d)-1));
end

function dd = drawdown_series(cumret)
% Drawdown series from a cumulative return vector.
    dd = cumret - cummax(cumret);
end

function rs = rolling_sharpe(x, W)
% Rolling annualised Sharpe ratio over a window of W days.
    rs = NaN(length(x),1);
    for i = W:length(x)
        win   = x(i-W+1:i);
        rs(i) = (mean(win)*252) / (std(win)*sqrt(252));
    end
end
