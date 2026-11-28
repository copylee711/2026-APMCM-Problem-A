# 翻译说明与待确认译法（NOTES）

本次已将 `en/` 下全部 11 个 LaTeX 文件按英文终稿内容翻译至 `zh_new/` 下同名文件，所有 LaTeX 命令、环境、浮动体位置参数、图片宽度参数、`\label`/`\ref`/`\cite`、表格结构、数学公式及数值均与 `en/` 核对一致。以下列出少量拿不准或做了跨章统一的译法，供团队审阅时决定是否微调：

1. **`shelter`（安置点 vs 避难场所）**
   - `zh_old/` 中存在跨章混用：`00_abstract.tex`、`02_assumptions.tex`、`03_data.tex` 译为“安置点”，而 `08_p5.tex`、`09_evaluation.tex`、`10_letter.tex` 译为“避难场所”。
   - 新译文将泛指的 `shelter` 统一译为“安置点”（`collective shelters` → “集中安置点”，与“未安置人数”及防汛转移安置习惯一致），仅将 `08_p5.tex` 中特指的 POI 设施类别 `emergency shelters` 保留为“应急避难场所”。若团队希望在问题 5、评价与建议信中统一改回“避难场所”，可直接批量替换。

2. **`Hazard`（危险性 vs 致灾因子）**
   - `zh_old/` 在 `02_assumptions.tex` 中译为“致灾危险性”，在 `07_p4.tex` 与 `09_evaluation.tex` 中译为“致灾因子”。
   - 新译文全篇统一译为“危险性”（与“暴露度”“脆弱性”并列）。如团队习惯“致灾因子”或“致灾危险性”，可在 `02_assumptions.tex`、`07_p4.tex`、`09_evaluation.tex` 中统一调整。

3. **`10_letter.tex` 中的 `"base, larger, smaller"`**
   - 英文建议信有意使用较通俗的表述 `“base, larger, smaller”`（而非问题 5 正文的 `base / expanded / contracted`）。新译文据此译为“基准、更大、更小”；若希望与正文情景命名完全一致，可改为旧译文的“基准、扩张、收缩”。

4. **`06_p3.tex` 第 41 行的单位补写**
   - 英文原文为 `40.6 of whose 60.2\km were also flagged on the pre-flood scene`。为符合中文表达习惯，新译文沿用 `zh_old/` 的处理，在 40.6 后补写了 `\km`（“且后者 60.2\km 中有 40.6\km 在灾前影像上也被检出”），未改变任何数值或含义。

5. **`08_p5.tex` 第 37 行的 `person-minutes`**
   - 沿用 `zh_old/` 译为 `人$\cdot$分钟`（多出一个行内数学符号 `$\cdot$`）。若模板字体支持且希望不增加任何 `$...$`，可改为中文间隔号“人·分钟”。

6. **`08_p5.tex` 与 `10_letter.tex` 中的 `boats`（舟艇 vs 冲锋舟 / 船运）**
   - `assault boats` 译为“冲锋舟”，其余简写 `boats`、`boat capacity`、`by boat` 在新译文中统一译为“舟艇”“舟艇运力”“舟艇转运”（`zh_old/` 中同时出现了“舟艇”和“船运”）。如团队更偏好表格和正文中沿用“船运”，可酌情修改。
