任务：为论文附录生成以下 Python 文件的"英文展示副本"，写到 paper/code_en/ 下的同名相对路径（覆盖已存在的旧副本）。

源文件（在仓库根目录 D:/2026APMCM/2026-APMCM-Problem-A 下）：
- flood/p3_sampling.py
- flood/q4_assess.py
- flood/q5_rescue.py
- scripts/p3_round3.py
- scripts/p3_cd_sens.py
- scripts/p4_weight_check.py
- scripts/p5_extra.py
- scripts/fix_schem_p5.py

要求：
1. 只翻译：注释、文档字符串、字符串常量（包括 print 文本、DataFrame 中文列名、中文字典键与值、中文文件名中的中文部分）为简洁准确的英文。程序结构、变量名、函数名、运算、参数、顺序一律不改；不得增删任何语句。
2. 中文列名的英文译法须与 paper/code_en/ 下已有文件保持一致（例如已有副本里 "判读"→"label"、"编号"→"id"、"层名"→"stratum_name"、"乡镇"→"town" 等，先查已有的 paper/code_en/flood/p3_sampling.py、q4_assess.py、q5_rescue.py 旧副本沿用其译法）。
3. 若源代码有中文标识符（变量名、属性名，例如 df.判读、df.编号），按同一映射改成英文标识符（例如 df.label、df.id），并保证同一文件内一致。
4. 输出文件中不得残留任何中文字符（CJK）。
5. 不要修改任何源文件，只写 paper/code_en/ 下的这 8 个副本。完成后简要列出写了哪些文件。
