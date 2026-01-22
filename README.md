# 🚀 智能股票分析助手 (Stock AI Assistant)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LangChain-0.2%2B-green?logo=chainlink&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/TensorFlow-2.13%2B-orange?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Streamlit-1.30%2B-red?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/RAG--Anything-Integrated-purple" alt="RAG-Anything">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

<p align="center">
  <b>一个基于大语言模型的智能股票分析系统，集成 RAG-Anything 框架和深度学习预测模型，提供全方位的投资决策支持。</b>
</p>

---

## 📋 目录

- [功能特点](#-功能特点)
- [系统架构](#-系统架构)
- [快速开始](#-快速开始)
- [使用指南](#-使用指南)
- [API 密钥配置](#-api-密钥配置)
- [模块说明](#-模块说明)
- [技术指标](#-技术指标)
- [配置选项](#-配置选项)
- [故障排除](#-故障排除)
- [贡献指南](#-贡献指南)
- [免责声明](#️-免责声明)

---

## ✨ 功能特点

### 🎯 核心功能

| 功能 | 描述 |
|------|------|
| 📈 **实时市场数据** | 通过 Alpha Vantage API 获取股票价格、成交量、财务报表等数据 |
| 🔧 **技术分析** | 20+ 技术指标计算，包括 RSI、MACD、布林带、随机指标等 |
| 📊 **基本面分析** | 财务比率、估值指标、财务健康度评估、行业对比 |
| 📰 **新闻情感分析** | 实时新闻获取和 AI 驱动的市场情感分析 |
| 🤖 **AI 智能助手** | 基于 LangChain 的对话式分析，支持自然语言交互 |
| 🔮 **股价预测** | LSTM 神经网络 + Prophet 时间序列双模型预测 |
| 📋 **报告生成** | 一键生成专业的综合分析报告（JSON/PDF） |
| 🔄 **策略回测** | 基于 Backtrader 的历史数据策略验证系统 |

### 🛠️ 技术亮点

- **RAG-Anything 集成**: 处理财报 PDF、技术图表、数据表格等多模态数据
- **LangChain Agent**: 智能工具调用和多步推理能力
- **LSTM 预测模型**: 基于技术指标的深度学习股价预测
- **Prophet 预测**: Facebook 时间序列预测模型作为辅助验证
- **Streamlit 界面**: 现代化、响应式 Web 交互界面
- **异步处理**: 高效的并发数据获取和处理
- **智能缓存**: 本地缓存机制，减少 API 调用，提升响应速度

---

## 🏗️ 系统架构

```
stock-analysis-assistant/
│
├── 📁 config/                    # 配置模块
│   └── settings.py               # 全局配置（模型、缓存、API限流）
│
├── 📁 data/                      # 数据获取层
│   ├── alpha_vantage_client.py   # Alpha Vantage API 客户端
│   ├── news_client.py            # News API 客户端
│   └── data_processor.py         # 数据处理和转换
│
├── 📁 analysis/                  # 分析引擎
│   ├── technical_analysis.py     # 技术分析（20+指标）
│   ├── fundamental_analysis.py   # 基本面分析
│   └── fundamental_analysis_enhanced.py  # 增强版基本面分析
│
├── 📁 prediction/                # 预测模块
│   └── stock_predictor.py        # LSTM + Prophet 股价预测
│
├── 📁 tools/                     # LangChain 工具
│   ├── agent_builder.py          # Agent 构建器
│   ├── simple_agent.py           # 简化版 Agent
│   └── simple_agent_enhanced.py  # 增强版 Agent
│
├── 📁 backtest/                  # 回测系统
│   └── backtester.py             # Backtrader 回测引擎
│
├── 📁 rag/                       # RAG 知识增强
│   ├── rag_config.py             # RAG 配置
│   └── enhanced_rag_manager.py   # 增强 RAG 管理器
│
├── 📁 utils/                     # 工具函数
│   ├── logger.py                 # 日志系统
│   └── helpers.py                # 辅助函数
│
├── 📁 data_storage/              # 数据存储
│   ├── market_data/              # 市场数据缓存
│   ├── news_data/                # 新闻数据缓存
│   ├── financial_reports/        # 财务报告
│   └── technical_charts/         # 技术图表
│
├── 📁 rag_storage/               # RAG 知识库
│   ├── documents/                # 文档存储
│   └── indexes/                  # 向量索引
│
├── 📁 output/                    # 输出目录
├── 📁 logs/                      # 日志文件
│
├── 📄 app.py                     # Streamlit 主应用（完整版）
├── 📄 app_simple.py              # 简化版应用
├── 📄 app_with_rag.py            # RAG 增强版应用
├── 📄 main.py                    # 统一启动入口
├── 📄 start.py                   # 快速启动脚本
├── 📄 requirements.txt           # 依赖列表
└── 📄 .env                       # 环境变量配置
```

---

## 🚀 快速开始

### 1️⃣ 克隆项目

```bash
git clone https://github.com/yourusername/stock-analysis-assistant.git
cd stock-analysis-assistant
```

### 2️⃣ 创建虚拟环境

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3️⃣ 一键安装设置

```bash
python main.py --mode setup
```

这将自动完成以下步骤：
- 创建项目目录结构
- 检查环境配置
- 安装所有依赖
- 创建 `.env` 配置模板

### 4️⃣ 配置 API 密钥

编辑 `.env` 文件，填入你的 API 密钥：

```env
# OpenAI API（必需）
OPENAI_API_KEY=sk-your-openai-api-key

# Alpha Vantage API（必需）
ALPHA_VANTAGE_API_KEY=your-alpha-vantage-key

# News API（必需）
NEWS_API_KEY=your-news-api-key
```

### 5️⃣ 启动应用

```bash
# Web 界面（推荐）
python main.py

# 或直接使用 Streamlit
streamlit run app.py
```

访问 **http://localhost:8501** 开始使用！

---

## 📖 使用指南

### Web 界面操作

1. **选择股票**: 在侧边栏输入股票代码（如 AAPL, GOOGL, MSFT）
2. **市场数据**: 查看实时价格、K线图、成交量分布
3. **技术分析**: 点击"运行技术分析"查看 RSI、MACD、布林带等指标
4. **基本面分析**: 查看财务比率、估值指标、财务健康度评分
5. **新闻情感**: 获取最新新闻和 AI 市场情感分析
6. **股价预测**: 使用 LSTM/Prophet 模型预测未来走势
7. **AI 助手**: 向 AI 提问任何股票相关问题
8. **生成报告**: 一键生成综合分析报告

### 命令行模式

```bash
python main.py --mode cli
```

支持的命令示例：
- `分析AAPL` - 综合分析苹果公司
- `AAPL的技术面如何？` - 技术分析
- `AAPL的财务状况怎么样？` - 基本面分析
- `AAPL最近有什么新闻？` - 新闻获取
- `给我AAPL的投资建议` - AI 投资建议

### Python 代码示例

```python
import asyncio
from analysis.technical_analysis import TechnicalAnalyzer
from analysis.fundamental_analysis import FundamentalAnalyzer
from prediction.stock_predictor import StockPredictor

async def analyze_stock(symbol: str):
    # 技术分析
    tech_analyzer = TechnicalAnalyzer()
    tech_result = await tech_analyzer.analyze(symbol)
    print(f"RSI: {tech_result['indicators']['RSI']:.2f}")
    print(f"MACD信号: {tech_result['signals']['MACD']}")
    
    # 基本面分析
    fund_analyzer = FundamentalAnalyzer()
    fund_result = await fund_analyzer.analyze(symbol)
    print(f"PE比率: {fund_result['valuation']['PE_ratio']:.2f}")
    print(f"投资建议: {fund_result['recommendation']['action']}")
    
    # 股价预测
    predictor = StockPredictor(lookback_period=60, forecast_days=30)
    prediction = await predictor.predict(symbol)
    print(f"30日预测涨幅: {prediction['expected_return']:.2%}")

asyncio.run(analyze_stock("AAPL"))
```

### 策略回测示例

```python
from backtest.backtester import Backtester, TechnicalStrategy

# 创建回测器
backtester = Backtester()

# 运行回测
result = backtester.run_backtest(
    symbol="AAPL",
    strategy_class=TechnicalStrategy,
    start_date="2023-01-01",
    end_date="2024-01-01",
    initial_cash=100000
)

print(f"总收益率: {result['total_return']:.2f}%")
print(f"夏普比率: {result['sharpe_ratio']:.2f}")
print(f"最大回撤: {result['max_drawdown']:.2f}%")
print(f"胜率: {result['win_rate']:.2%}")
```

---

## 🔑 API 密钥配置

| API | 用途 | 获取地址 |
|-----|------|----------|
| **OpenAI** | AI 分析、对话、RAG | [platform.openai.com](https://platform.openai.com/api-keys) |
| **Alpha Vantage** | 股票市场数据 | [alphavantage.co](https://www.alphavantage.co/support/#api-key) |
| **News API** | 新闻数据 | [newsapi.org](https://newsapi.org/register) |

---

## 📦 模块说明

### 技术分析模块 (`analysis/technical_analysis.py`)

提供 20+ 技术指标计算：

| 类别 | 指标 |
|------|------|
| 趋势指标 | SMA、EMA、WMA、DEMA、TEMA |
| 动量指标 | RSI、MACD、Stochastic、Williams %R、ROC |
| 波动指标 | 布林带、ATR、Keltner Channel |
| 成交量指标 | OBV、Volume MA、VWAP |
| 其他 | ADX、CCI、Ichimoku Cloud |

### 预测模块 (`prediction/stock_predictor.py`)

- **LSTM 模型**: 多层 LSTM 网络，基于技术指标特征预测
- **Prophet 模型**: Facebook 时间序列预测，捕捉趋势和季节性
- **集成预测**: 结合两个模型的预测结果，提供置信区间

### 回测模块 (`backtest/backtester.py`)

内置策略：
- `TechnicalStrategy`: 基于技术指标的交易策略
- `MACDStrategy`: MACD 金叉死叉策略
- `RSIStrategy`: RSI 超买超卖策略
- `BollingerStrategy`: 布林带突破策略

---

## ⚙️ 配置选项

编辑 `config/settings.py` 或 `.env` 文件：

```python
# 模型配置
LLM_MODEL = "gpt-4o-mini"           # 对话模型
VISION_MODEL = "gpt-4o"              # 视觉模型（RAG）
EMBEDDING_MODEL = "text-embedding-3-large"  # 嵌入模型

# 缓存配置
CACHE_ENABLED = True                 # 启用缓存
CACHE_TTL = 3600                     # 缓存时间（秒）

# API 限流
ALPHA_VANTAGE_RATE_LIMIT = 5         # 每分钟请求数
NEWS_API_RATE_LIMIT = 500            # 每天请求数

# 预测配置
PREDICTION_LOOKBACK = 60             # 回望期（天）
PREDICTION_FORECAST = 30             # 预测期（天）
```

---

## ❓ 故障排除

### 常见问题

<details>
<summary><b>1. API 限制错误 (Rate Limit)</b></summary>

- Alpha Vantage 免费版每分钟限制 5 次请求
- 启用缓存可减少重复调用：`CACHE_ENABLED=true`
- 考虑升级到付费 API 计划

</details>

<details>
<summary><b>2. LangChain 导入错误</b></summary>

系统支持多版本 LangChain 自动适配，如遇问题：
```bash
pip install --upgrade langchain langchain-openai langchain-community
```

</details>

<details>
<summary><b>3. TensorFlow 安装失败</b></summary>

```bash
# macOS Apple Silicon
pip install tensorflow-macos tensorflow-metal

# 其他系统
pip install tensorflow==2.13.0
```

</details>

<details>
<summary><b>4. 股票数据获取失败</b></summary>

- 验证 API 密钥是否正确
- 检查网络连接
- 确认股票代码格式正确（美股代码，如 AAPL）
- 查看 `logs/app.log` 获取详细错误信息

</details>

---

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

---

## ⚠️ 免责声明

> **重要提醒**
> - 本工具仅供**学习和研究**使用
> - **不构成任何投资建议**
> - 投资有风险，入市需谨慎
> - 使用本工具产生的任何投资决策后果由用户**自行承担**
> - 股价预测基于历史数据，**不保证准确性**

---

## 🙏 致谢

- [RAG-Anything](https://github.com/HKUDS/RAG-Anything) - 香港大学多模态 RAG 框架
- [LangChain](https://github.com/langchain-ai/langchain) - LLM 应用开发框架
- [Streamlit](https://streamlit.io/) - Web 应用框架
- [Backtrader](https://www.backtrader.com/) - 策略回测框架
- [TensorFlow](https://www.tensorflow.org/) - 深度学习框架
- [Prophet](https://facebook.github.io/prophet/) - 时间序列预测
- [Alpha Vantage](https://www.alphavantage.co/) - 金融数据 API
- [News API](https://newsapi.org/) - 新闻数据 API

---

<p align="center">
  <b>Made with ❤️ by AI Stock Analysis Team</b>
</p>

<p align="center">
  如果觉得有帮助，请给个 ⭐ Star 支持一下！
</p>
