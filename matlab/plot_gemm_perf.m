here   = fileparts(mfilename('fullpath'));
resDir = fullfile(here, '..', 'results');
figDir = fullfile(resDir, 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end

T   = readtable(fullfile(resDir, 'gemm_results.csv'), 'TextType', 'string');
dev = readtable(fullfile(resDir, 'device.csv'), 'TextType', 'string');
if any(T.passed == 0)
    warning('Excluding rows that failed the correctness check:');
    disp(T(T.passed == 0, {'version', 'N', 'max_rel_err'}));
end
T = T(T.passed == 1, :);
sizes = unique(T.N);

ver    = ["v1_naive", "v2_tiled", "v3_coarse1d", "v4_coarse2d", "v5_vec4", "v6_wmma", "v7_wmma_vec"];
label  = ["v1 naive", "v2 smem tiling", "v3 1D coarsening", "v4 2D coarsening", "v5 float4 loads", "v6 WMMA", "v7 WMMA + 128-bit loads"];
col    = hexcol(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]);
mk     = ["o", "s", "d", "^", "v", "p", "h"];
refCol = [0.40 0.40 0.40];
has    = ismember(ver, T.version);

%% Throughput by matrix size and precision
f  = figure('Color', 'w', 'Position', [100 100 1150 430]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
panels = {1:5, "cublas_sgemm", "FP32 (CUDA cores)"; 6:7, "cublas_gemmex", "FP16 in, FP32 accumulate (tensor cores)"};
for g = 1:2
    ax = nexttile(tl); styleax(ax);
    R = T(T.version == panels{g, 2}, :);
    plot(ax, R.N, R.gflops, '--', 'Color', refCol, 'LineWidth', 1.5, 'DisplayName', 'cuBLAS');
    for i = panels{g, 1}(has(panels{g, 1}))
        R = T(T.version == ver(i), :);
        plot(ax, R.N, R.gflops, '-', 'Marker', mk(i), 'Color', col(i, :), 'MarkerFaceColor', col(i, :), ...
             'LineWidth', 1.5, 'MarkerSize', 6, 'DisplayName', label(i));
    end
    if g == 1
        yline(ax, dev.peak_fp32_gflops, ':', sprintf('FP32 peak %.0f GFLOPS', dev.peak_fp32_gflops), ...
              'Color', refCol, 'LineWidth', 1.2, 'LabelHorizontalAlignment', 'left', 'HandleVisibility', 'off');
    end
    set(ax, 'XScale', 'log', 'YScale', 'log', 'XTick', sizes);
    xlabel(ax, 'Matrix size N  (M = N = K)'); ylabel(ax, 'GFLOPS'); title(ax, panels{g, 3});
    legend(ax, 'Location', 'southeast', 'Box', 'off');
end
title(tl, sprintf('GEMM throughput vs size - %s', dev.name), 'FontWeight', 'bold');
savefig2(f, figDir, 'fig1_gflops_vs_size');

%% Throughput at the largest size
Nmax = max(T.N);
S    = T(T.N == Nmax, :);
idx  = find(ismember(ver, S.version));
row  = arrayfun(@(i) find(S.version == ver(i), 1), idx);
tf   = S.gflops(row)' / 1e3;
f  = figure('Color', 'w', 'Position', [100 100 1000 460]);
ax = axes(f); styleax(ax);
b  = bar(ax, 1:numel(idx), tf, 0.7, 'FaceColor', 'flat', 'EdgeColor', 'w', 'LineWidth', 1);
b.CData = col(idx, :);
for k = 1:numel(idx)
    txt = sprintf('%.2f', tf(k));
    if k > 1, txt = sprintf('%s\n\\times%.1f', txt, tf(k) / tf(k - 1)); end
    text(ax, k, tf(k), txt, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 9, 'Color', [0.1 0.1 0.1]);
end
refs = ["cublas_sgemm", "cuBLAS FP32"; "cublas_gemmex", "cuBLAS FP16 tensor core"];
for r = 1:2
    v = S.gflops(S.version == refs(r, 1)) / 1e3;
    if ~isempty(v)
        yline(ax, v, '--', sprintf('%s %.1f', refs(r, 2), v), 'Color', refCol, 'LineWidth', 1.2, 'LabelHorizontalAlignment', 'left');
    end
end
set(ax, 'XTick', 1:numel(idx), 'XTickLabel', label(idx), 'XTickLabelRotation', 20);
ylim(ax, [0, 1.18 * max([tf, S.gflops' / 1e3])]);
ylabel(ax, 'TFLOPS'); title(ax, sprintf('Each commit at N = %d  (label: TFLOPS, \\times speed-up vs previous commit)', Nmax));
savefig2(f, figDir, 'fig2_per_commit_bar');

%% Throughput relative to cuBLAS
f  = figure('Color', 'w', 'Position', [100 100 800 450]);
ax = axes(f); styleax(ax);
for i = find(has)
    R = T(T.version == ver(i), :);
    plot(ax, R.N, R.pct_cublas, '-', 'Marker', mk(i), 'Color', col(i, :), 'MarkerFaceColor', col(i, :), ...
         'LineWidth', 1.5, 'MarkerSize', 6, 'DisplayName', label(i));
end
yline(ax, 100, '--', 'cuBLAS', 'Color', refCol, 'LineWidth', 1.2, 'HandleVisibility', 'off');
set(ax, 'XScale', 'log', 'XTick', sizes);
xlabel(ax, 'Matrix size N  (M = N = K)'); ylabel(ax, '% of cuBLAS throughput');
title(ax, 'Share of cuBLAS reached (FP32 versions vs Sgemm, FP16 versions vs GemmEx)');
legend(ax, 'Location', 'eastoutside', 'Box', 'off');
savefig2(f, figDir, 'fig3_pct_cublas');

%% Roofline for compulsory DRAM traffic
% Reading A and B once and writing C once gives N/6 FLOP/byte for FP32 or N/4 for FP16 inputs.
f  = figure('Color', 'w', 'Position', [100 100 800 480]);
ax = axes(f); styleax(ax);
ai = logspace(-1, 4, 400);
plot(ax, ai, min(dev.peak_fp32_gflops, dev.dram_bw_gbs * ai), '-', 'Color', refCol, 'LineWidth', 2, 'DisplayName', ...
     sprintf('roof: %.0f GB/s, %.0f GFLOPS FP32', dev.dram_bw_gbs, dev.peak_fp32_gflops));
for i = find(has)
    R = T(T.version == ver(i), :);
    plot(ax, R.N ./ (6 - 2 * (R.precision == "fp16")), R.gflops, '-', 'Marker', mk(i), 'Color', col(i, :), ...
         'MarkerFaceColor', col(i, :), 'LineWidth', 1.5, 'MarkerSize', 6, 'DisplayName', label(i));
end
set(ax, 'XScale', 'log', 'YScale', 'log');
xlabel(ax, 'Arithmetic intensity (FLOP / byte, compulsory DRAM traffic)'); ylabel(ax, 'GFLOPS');
title(ax, 'Roofline (points left to right: N = 128 ... 4096)');
legend(ax, 'Location', 'eastoutside', 'Box', 'off');
savefig2(f, figDir, 'fig4_roofline');

%% Summary at the largest size
v1  = S.gflops(S.version == "v1_naive") / 1e3;
if isempty(v1), v1 = NaN; end
Summary = table(ver(idx)', S.commit(row), tf', [NaN, tf(2:end) ./ tf(1:end - 1)]', ...
                tf' / v1, S.pct_cublas(row), 'VariableNames', {'version', 'commit', 'TFLOPS', 'speedup_vs_prev', 'speedup_vs_v1', 'pct_cublas'});
disp(Summary);
writetable(Summary, fullfile(resDir, 'summary.csv'));
fprintf('figures written to %s\n', figDir);

%% Plot helpers
function c = hexcol(h)
    h = char(erase(h(:), "#"));
    c = [hex2dec(h(:, 1:2)), hex2dec(h(:, 3:4)), hex2dec(h(:, 5:6))] / 255;
end

function styleax(ax)
    hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
    set(ax, 'GridAlpha', 0.12, 'MinorGridAlpha', 0.05, 'TickDir', 'out', 'FontSize', 10, ...
            'XColor', [0.35 0.35 0.35], 'YColor', [0.35 0.35 0.35]);
end

function savefig2(f, d, name)
    exportgraphics(f, fullfile(d, [name '.png']), 'Resolution', 200);
    exportgraphics(f, fullfile(d, [name '.pdf']), 'ContentType', 'vector');
end
