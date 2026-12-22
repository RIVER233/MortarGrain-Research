# MortarGrain-Research · 砂浆骨料堆积 0.2.0

> **本版本为改写后的历史版本，仅供非商业学术研究。**
> 使用本项目自有代码、文档和数据前须取得权利人书面授权。禁止商业使用。分发原版、修改版、二进制或部分内容前，须另获书面许可。获准分发时必须保留全部版权声明、[许可全文及免责声明](LICENSE)和适用的[第三方声明](notices/)。

This rewritten historical edition is for non-commercial academic research only.

本版采用历史粒表重新计算初始位置与几何，结果可能与早期记录不同。引用时请注明软件版本、工况和所作修改。

请先打开 [使用指南](使用指南.md)，按第一节安装。运行环境为 Ubuntu 24.04 x86_64 和 Python 3.12。

| 目标 | 安装后的命令 |
|---|---|
| 检查环境 | `laguerre doctor` |
| 运行小算例 | `laguerre run smoke` |
| 复核结果 | `laguerre check runs/smoke` |
| 导出逐粒 STL | `laguerre export runs/smoke` |
| 预览等厚方案 | `laguerre prepare C1 --out preview/C1` |
| 预览限幅方案 | `laguerre prepare C2 --out preview/C2` |
| 生成可编辑配置 | `laguerre example custom --out sand.json` |

预览只计算输入粒表和浆体分配。完整求解使用 `run` 并选择新的输出目录。
