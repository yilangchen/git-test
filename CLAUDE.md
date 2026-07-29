# CLAUDE.md

本文件为 Claude Code 在操作此仓库中的代码时提供指引。

## 项目概述

基于机器学习的地震资料品质自动评价系统 — 一个 PyQt5 桌面 GUI 应用，使用随机森林（Random Forest）分类器，对地震炮集进行三个品质等级（好/中/差）的自动分级。分类器基于 17 个工程特征（RMS 能量、频谱特征、道间连续性、SNR、包络稳定性等）进行训练。

## 项目结构

### 应用代码 (`app/`)

```
01-code/
├── main.py                      # 程序入口
├── requirements.txt             # 依赖包
├── generate_demo_data.py        # 合成演示数据生成器
├── RF.py                        # 原始研究原型（旧版）
├── Segd_read.py                 # 原始 SEG-D 读取器（旧版）
├── app/
│   ├── config.py                # 所有可调参数（RF、数据、类名）
│   ├── main_window.py           # 主窗口 + 侧边导航
│   ├── models/
│   │   ├── classifier.py        # RandomForest 封装（训练/增量/预测/保存/加载）
│   │   ├── feature_extractor.py # 17维特征提取（自适应炮集长度）
│   │   └── project_manager.py   # 项目生命周期（创建/打开/保存数据/原始炮集）
│   ├── pages/
│   │   ├── welcome_page.py      # 首页 — 最近项目、快捷操作
│   │   ├── project_page.py      # 新建项目 + 参数配置
│   │   ├── data_page.py         # 数据加载（.npy / SEG-D / 特征矩阵）
│   │   ├── browse_page.py       # 逐炮可视化（matplotlib）
│   │   ├── classify_page.py     # 训练 / 批量预测 / 结果表格 / 导出 CSV
│   │   └── correct_page.py      # 人工修正标签 + 增量重训练
│   └── utils/
│       ├── __init__.py          # I/O 辅助函数（load_npy_data, ensure_3d）
│       └── segd_reader.py       # SEG-D 格式解析器 + 批量读取
```

## 数据流程

1. **项目** → 创建或打开已有项目（存储数据 + 配置 + 模型）
2. **数据加载** → 3 种模式：
   - `.npy` 原始炮集 → 自动提取特征
   - SEG-D 文件（单个或文件夹）→ 自动提取特征
   - 预提取的特征矩阵 + 标签
3. **数据浏览** → 逐炮可视化，支持前进/后退/步进跳转、色图控制、显示/隐藏图像
4. **分类** → 训练RF模型 → 批量预测 → 查看结果（概率、置信度）→ 导出 CSV
5. **修正** → 检查预测结果、手工修改标签 → 增量重训练（新增决策树）或完整重训练

## 关键设计思路

- **自适应窗口比例**：SNR 噪声/信号窗口以总道长的比例指定（如噪声 = 前 10%），而非固定采样点数——因此 1000 点和 3001 点的炮集可以共用同一套参数。
- **增量训练**：`incremental_train()` 将旧决策树与新树的合并，而非从头重新训练。
- **项目持久化**：每个项目是一个目录，包含 `project_config.json`、`features.npy`、`labels.npy`、`model.pkl`，以及可选的 `raw_shots.npy`。

## 依赖

- PyQt5（GUI）
- numpy（数据数组）
- scipy（Hilbert 变换、统计）
- scikit-learn（RandomForestClassifier）
- matplotlib（可视化）

## 常用命令

```bash
# 创建虚拟环境 & 安装依赖
uv venv uv_env/.venv
uv pip install --python uv_env/.venv/bin/python -r requirements.txt

# 运行 GUI
uv_env/.venv/bin/python main.py

# 生成演示数据（300 炮，3 类）
uv_env/.venv/bin/python generate_demo_data.py
```

## 主要默认参数

- 随机森林：300 棵树，max_depth=15，test_size=0.2
- 特征：每炮 17 维
- 3 类别：好 (Good, 0) / 中 (Medium, 1) / 差 (Bad, 2)
- SNR 噪声窗口：道的前 10%
- SNR 信号窗口：道的 20%–70%
- SEG-D 常量：VOL_HDR=4448B, TR_HDR=436B, TR_TOTAL=12440B, TR_DATA=12004B（=3001 float32 采样点）

## UI 页面 & 导航

| 页面键 | 侧边栏标签 | 功能 |
|---|---|---|
| welcome | 🏠 Home | 最近项目、新建/打开项目 |
| project | ⚙️ Project Config | 创建项目、调优 RF/数据参数 |
| data | 📂 Data Management | 加载 .npy / SEG-D / 特征矩阵 |
| browse | 👁 Data Browse | 逐炮可视化、导航 |
| classify | 🔮 Classification | 训练、预测、导出 |
| correct | ✏️ Correct Labels | 手动修正、重训练 |
