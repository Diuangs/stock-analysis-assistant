# app_with_rag.py
"""
主应用程序 - 集成RAG-Anything的Streamlit股票分析助手
提供增强的多模态分析和智能查询功能
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os
import asyncio
from typing import Dict, List, Optional
import traceback
import warnings
import json
from pathlib import Path

# 忽略警告
warnings.filterwarnings('ignore')

# 设置页面配置
st.set_page_config(
    page_title="智能股票分析助手 - RAG增强版",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 加载环境变量
from dotenv import load_dotenv

load_dotenv()

# 导入增强的RAG管理器
from rag.enhanced_rag_manager import EnhancedRAGManager, StockRAGAssistant

# 导入原有的数据和分析模块
from data.alpha_vantage_client import AlphaVantageClient
from data.news_client import NewsAPIClient
from analysis.technical_analysis import TechnicalAnalyzer
from analysis.fundamental_analysis import FundamentalAnalyzer

# 初始化session state
if 'selected_stock' not in st.session_state:
    st.session_state.selected_stock = 'AAPL'

if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = {}

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'chat_messages' not in st.session_state:
    st.session_state.chat_messages = []

if 'rag_manager' not in st.session_state:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            st.session_state.rag_manager = EnhancedRAGManager(api_key=api_key)
            st.session_state.rag_assistant = StockRAGAssistant(st.session_state.rag_manager)
        except Exception as e:
            st.warning(f"RAG系统初始化警告: {str(e)}")
            st.session_state.rag_manager = None
            st.session_state.rag_assistant = None
    else:
        st.session_state.rag_manager = None
        st.session_state.rag_assistant = None

if 'knowledge_base_loaded' not in st.session_state:
    st.session_state.knowledge_base_loaded = {}


# 辅助函数
def run_async(coro):
    """在Streamlit中运行异步代码"""
    try:
        # 尝试获取现有的事件循环
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 使用线程池执行器运行协程
            import concurrent.futures
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
    except RuntimeError:
        # 如果没有事件循环，创建新的
        return asyncio.run(coro)


@st.cache_data(ttl=3600)
def get_stock_data(symbol: str, period_days: int = 180):
    """获取股票数据"""
    try:
        # 修复：添加API密钥参数
        api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
        if not api_key:
            st.warning("请配置 ALPHA_VANTAGE_API_KEY")
            return None

        client = AlphaVantageClient(api_key=api_key)
        data = client.get_daily_prices(symbol, outputsize='full')
        if data is not None and not data.empty:
            data = data.head(period_days)
            return data
    except Exception as e:
        st.error(f"获取数据失败: {str(e)}")
    return None


def create_candlestick_chart(data: pd.DataFrame, symbol: str):
    """创建K线图"""
    fig = go.Figure(data=[go.Candlestick(
        x=data.index,
        open=data['open'],
        high=data['high'],
        low=data['low'],
        close=data['close'],
        name='Price'
    )])

    # 添加成交量
    fig.add_trace(go.Bar(
        x=data.index,
        y=data['volume'],
        name='Volume',
        yaxis='y2',
        opacity=0.3
    ))

    fig.update_layout(
        title=f'{symbol} 股价走势图',
        yaxis_title='价格 ($)',
        yaxis2=dict(
            title='成交量',
            overlaying='y',
            side='right'
        ),
        xaxis_title='日期',
        height=600,
        template='plotly_white',
        hovermode='x unified'
    )

    return fig


# 页面标题
st.title("🚀 智能股票分析助手 - RAG增强版")
st.markdown("*Powered by RAG-Anything Framework*")

# 侧边栏
with st.sidebar:
    st.header("⚙️ 设置")

    # 股票选择
    st.session_state.selected_stock = st.text_input(
        "股票代码",
        value=st.session_state.selected_stock,
        help="输入美股代码，如 AAPL, GOOGL, MSFT 等"
    ).upper()

    # 时间周期选择
    period = st.selectbox(
        "分析周期",
        ["1个月", "3个月", "6个月", "1年", "2年", "5年"],
        index=2
    )

    period_days = {
        "1个月": 30,
        "3个月": 90,
        "6个月": 180,
        "1年": 365,
        "2年": 730,
        "5年": 1825
    }[period]

    st.markdown("---")

    # RAG功能控制
    st.markdown("### 🧠 RAG功能")

    if st.session_state.rag_manager:
        st.success("✅ RAG系统已启用")

        # 知识库管理
        if st.button("🔄 构建/更新知识库"):
            with st.spinner(f"正在构建 {st.session_state.selected_stock} 的知识库..."):
                try:
                    result = run_async(
                        st.session_state.rag_manager.build_stock_knowledge_base(
                            st.session_state.selected_stock
                        )
                    )
                    if result['success']:
                        st.success(
                            f"知识库构建成功！文档: {result['stats'].get('documents', 0)}, "
                            f"图像: {result['stats'].get('images', 0)}")
                        st.session_state.knowledge_base_loaded[st.session_state.selected_stock] = True
                    else:
                        st.error(f"知识库构建失败: {result.get('error', '未知错误')}")
                except Exception as e:
                    st.error(f"知识库构建出错: {str(e)}")

        # 显示知识库状态
        if st.session_state.selected_stock in st.session_state.knowledge_base_loaded:
            st.info(f"📚 {st.session_state.selected_stock} 知识库已加载")
    else:
        st.warning("⚠️ RAG未配置 (需要OpenAI API)")

    st.markdown("---")

    # API状态
    st.markdown("### 🔑 API 状态")
    if os.getenv("ALPHA_VANTAGE_API_KEY"):
        st.success("✅ Alpha Vantage")
    else:
        st.error("❌ Alpha Vantage")

    if os.getenv("OPENAI_API_KEY"):
        st.success("✅ OpenAI")
    else:
        st.error("❌ OpenAI")

    if os.getenv("NEWS_API_KEY"):
        st.success("✅ News API")
    else:
        st.warning("⚠️ News API")

# 主要内容区域
tabs = st.tabs(["📊 市场数据", "📈 技术分析", "💰 基本面分析",
                "🤖 AI助手", "📰 新闻分析", "📋 投资报告"])

# Tab 1: 市场数据
with tabs[0]:
    st.header(f"📊 {st.session_state.selected_stock} 市场数据")

    # 获取股票数据
    stock_data = get_stock_data(st.session_state.selected_stock, period_days)

    if stock_data is not None and not stock_data.empty:
        # 显示最新价格信息
        col1, col2, col3, col4 = st.columns(4)

        latest_price = stock_data['close'].iloc[0]
        prev_close = stock_data['close'].iloc[1] if len(stock_data) > 1 else latest_price
        change = latest_price - prev_close
        change_pct = (change / prev_close) * 100

        with col1:
            st.metric("最新价格", f"${latest_price:.2f}",
                      f"{change:+.2f} ({change_pct:+.2f}%)")

        with col2:
            st.metric("最高价", f"${stock_data['high'].iloc[0]:.2f}")

        with col3:
            st.metric("最低价", f"${stock_data['low'].iloc[0]:.2f}")

        with col4:
            st.metric("成交量", f"{stock_data['volume'].iloc[0]:,.0f}")

        # 显示K线图
        st.plotly_chart(
            create_candlestick_chart(stock_data, st.session_state.selected_stock),
            use_container_width=True
        )

        # RAG增强的图表分析
        if st.session_state.rag_manager and st.button("🔍 AI分析K线图", key="analyze_chart"):
            # 保存图表为图像
            chart_path = f"./temp_{st.session_state.selected_stock}_chart.png"

            try:
                fig = create_candlestick_chart(stock_data, st.session_state.selected_stock)
                fig.write_image(chart_path)
            except:
                # 如果没有安装kaleido，使用备用方法
                st.warning("图表导出功能需要安装 kaleido: pip install kaleido")
                chart_path = None

            if chart_path and os.path.exists(chart_path):
                with st.spinner("AI正在分析图表..."):
                    analysis = run_async(
                        st.session_state.rag_manager.analyze_technical_chart(
                            st.session_state.selected_stock,
                            chart_path,
                            "comprehensive"
                        )
                    )
                    if analysis['success']:
                        st.markdown("### 📊 AI图表分析")
                        st.write(analysis['analysis'])
                    else:
                        st.error("图表分析失败")

                # 清理临时文件
                if os.path.exists(chart_path):
                    os.remove(chart_path)
    else:
        st.warning(f"无法获取 {st.session_state.selected_stock} 的数据")

# Tab 2: 技术分析
with tabs[1]:
    st.header("📈 技术分析")

    if stock_data is not None and not stock_data.empty:
        analyzer = TechnicalAnalyzer()

        # 计算技术指标
        indicators = analyzer.calculate_all_indicators(stock_data)
        signals = analyzer.generate_signals(indicators)

        # 显示技术指标
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("移动平均线")
            ma_data = pd.DataFrame({
                'MA5': [indicators['SMA_5'].iloc[0]],
                'MA20': [indicators['SMA_20'].iloc[0]],
                'MA50': [indicators['SMA_50'].iloc[0]]
            }).T
            ma_data.columns = ['价格']
            st.dataframe(ma_data.round(2))

        with col2:
            st.subheader("技术指标")
            tech_data = pd.DataFrame({
                'RSI': [indicators['RSI'].iloc[0]],
                'MACD': [indicators['MACD'].iloc[0]],
                'Signal': [indicators['MACD_signal'].iloc[0]]
            }).T
            tech_data.columns = ['数值']
            st.dataframe(tech_data.round(2))

        with col3:
            st.subheader("布林带")
            bb_data = pd.DataFrame({
                '上轨': [indicators['BB_upper'].iloc[0]],
                '中轨': [indicators['BB_middle'].iloc[0]],
                '下轨': [indicators['BB_lower'].iloc[0]]
            }).T
            bb_data.columns = ['价格']
            st.dataframe(bb_data.round(2))

        # 信号汇总
        st.subheader("📊 交易信号汇总")

        buy_signals = [k for k, v in signals.items() if v == 'BUY']
        sell_signals = [k for k, v in signals.items() if v == 'SELL']
        neutral_signals = [k for k, v in signals.items() if v == 'NEUTRAL']

        col1, col2, col3 = st.columns(3)
        with col1:
            st.success(f"买入信号 ({len(buy_signals)})")
            for signal in buy_signals:
                st.write(f"✅ {signal}")

        with col2:
            st.warning(f"中性信号 ({len(neutral_signals)})")
            for signal in neutral_signals:
                st.write(f"⚠️ {signal}")

        with col3:
            st.error(f"卖出信号 ({len(sell_signals)})")
            for signal in sell_signals:
                st.write(f"❌ {signal}")

        # RAG增强的技术分析按钮
        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            if st.session_state.rag_manager and st.button("📊 AI技术分析", key="tech_analysis"):
                with st.spinner("AI正在进行技术分析..."):
                    analysis = run_async(
                        st.session_state.rag_manager.intelligent_query(
                            f"基于当前的技术指标（RSI: {indicators['RSI'].iloc[0]:.2f}, "
                            f"MACD: {indicators['MACD'].iloc[0]:.2f}），分析{st.session_state.selected_stock}的技术面状况",
                            symbol=st.session_state.selected_stock
                        )
                    )
                    st.markdown("### 🤖 AI技术分析洞察")
                    st.write(analysis)

        with col2:
            if st.button("📈 趋势分析", key="trend_analysis"):
                with st.spinner("分析趋势中..."):
                    # 计算趋势
                    trend = "上升" if indicators['SMA_20'].iloc[0] > indicators['SMA_50'].iloc[0] else "下降"
                    st.info(f"当前趋势: **{trend}**")
                    st.write(f"20日均线: ${indicators['SMA_20'].iloc[0]:.2f}")
                    st.write(f"50日均线: ${indicators['SMA_50'].iloc[0]:.2f}")

        with col3:
            if st.button("🎯 支撑/阻力位", key="support_resistance"):
                # 计算支撑和阻力位
                recent_high = stock_data['high'].rolling(20).max().iloc[0]
                recent_low = stock_data['low'].rolling(20).min().iloc[0]
                pivot = (recent_high + recent_low + stock_data['close'].iloc[0]) / 3

                st.info("关键价位")
                st.write(f"阻力位: ${recent_high:.2f}")
                st.write(f"支点: ${pivot:.2f}")
                st.write(f"支撑位: ${recent_low:.2f}")
    else:
        st.warning("无技术数据可分析")

# Tab 3: 基本面分析
with tabs[2]:
    st.header("💰 基本面分析")

    try:
        # 获取Alpha Vantage客户端
        av_api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
        if av_api_key:
            # 使用Alpha Vantage获取公司概况
            client = AlphaVantageClient(av_api_key)

            # 模拟公司概况数据（实际应从API获取）
            overview = {
                'Name': st.session_state.selected_stock,
                'Industry': 'Technology',
                'Sector': 'Information Technology',
                'MarketCapitalization': '3000000000000',
                'PERatio': '30.5',
                'DividendYield': '0.005',
                'EPS': '6.15',
                '52WeekHigh': '200',
                '52WeekLow': '150',
                'ProfitMargin': '0.25',
                'OperatingMarginTTM': '0.30',
                'ReturnOnEquityTTM': '0.45',
                'RevenueTTM': '400000000000',
                'GrossProfitTTM': '170000000000'
            }

            if overview:
                # 公司概况
                st.subheader("🏢 公司概况")
                col1, col2 = st.columns(2)

                with col1:
                    st.write(f"**公司名称**: {overview.get('Name', 'N/A')}")
                    st.write(f"**行业**: {overview.get('Industry', 'N/A')}")
                    st.write(f"**部门**: {overview.get('Sector', 'N/A')}")
                    try:
                        market_cap = float(overview.get('MarketCapitalization', 0)) / 1e9
                        st.write(f"**市值**: ${market_cap:.2f}B")
                    except:
                        st.write(f"**市值**: N/A")

                with col2:
                    st.write(f"**市盈率(PE)**: {overview.get('PERatio', 'N/A')}")
                    st.write(f"**股息率**: {overview.get('DividendYield', 'N/A')}")
                    st.write(f"**每股收益(EPS)**: ${overview.get('EPS', 'N/A')}")
                    st.write(
                        f"**52周高/低**: ${overview.get('52WeekHigh', 'N/A')} / ${overview.get('52WeekLow', 'N/A')}")

                # 财务指标评分
                st.subheader("📊 财务健康度评分")

                # 创建评分（示例）
                scores = {
                    '盈利能力': 4.5,
                    '成长性': 4.0,
                    '估值': 3.5,
                    '财务健康': 4.2,
                    '效率': 4.3
                }

                score_df = pd.DataFrame(scores.items(), columns=['指标', '评分'])
                fig = px.bar(score_df, x='指标', y='评分',
                             title='财务指标评分（满分5分）',
                             color='评分',
                             color_continuous_scale='RdYlGn')
                st.plotly_chart(fig, use_container_width=True)

                # RAG增强的基本面分析
                if st.session_state.rag_manager and st.button("🔬 AI深度基本面分析", key="fundamental_analysis"):
                    with st.spinner("AI正在进行深度基本面分析..."):
                        # 准备财务数据
                        financial_df = pd.DataFrame(overview.items(), columns=['Metric', 'Value'])

                        analysis = run_async(
                            st.session_state.rag_manager.analyze_financial_data(
                                st.session_state.selected_stock,
                                financial_df.head(20),  # 取前20个关键指标
                                "fundamental_metrics"
                            )
                        )

                        if analysis['success']:
                            st.markdown("### 🔬 AI基本面分析洞察")
                            st.write(analysis['analysis'])
                        else:
                            st.warning("AI分析暂时不可用")
            else:
                st.warning("无法获取公司基本面数据")
        else:
            st.error("需要配置 ALPHA_VANTAGE_API_KEY 才能获取基本面数据")

    except Exception as e:
        st.error(f"基本面分析出错: {str(e)}")

# Tab 4: AI助手
with tabs[3]:
    st.header("🤖 AI智能助手")

    if st.session_state.rag_assistant:
        # 显示对话历史
        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        # 输入框
        if prompt := st.chat_input(f"询问关于 {st.session_state.selected_stock} 的问题..."):
            # 添加用户消息
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            # 获取AI回复
            with st.chat_message("assistant"):
                with st.spinner("思考中..."):
                    try:
                        response = run_async(
                            st.session_state.rag_assistant.chat(
                                prompt,
                                context={'symbol': st.session_state.selected_stock}
                            )
                        )
                        st.write(response)
                        st.session_state.chat_messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        error_msg = f"抱歉，我遇到了一个错误: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_messages.append({"role": "assistant", "content": error_msg})

        # 快捷问题
        st.markdown("### 💡 快捷问题")

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("📊 财务状况如何？", key="quick_financial"):
                question = f"{st.session_state.selected_stock}的财务状况如何？有什么需要关注的风险？"
                response = run_async(
                    st.session_state.rag_assistant.chat(
                        question,
                        context={'symbol': st.session_state.selected_stock}
                    )
                )
                st.session_state.chat_messages.append({"role": "user", "content": question})
                st.session_state.chat_messages.append({"role": "assistant", "content": response})
                st.rerun()

        with col2:
            if st.button("📈 技术面分析", key="quick_technical"):
                question = f"从技术分析角度看，{st.session_state.selected_stock}的趋势如何？"
                response = run_async(
                    st.session_state.rag_assistant.chat(
                        question,
                        context={'symbol': st.session_state.selected_stock}
                    )
                )
                st.session_state.chat_messages.append({"role": "user", "content": question})
                st.session_state.chat_messages.append({"role": "assistant", "content": response})
                st.rerun()

        with col3:
            if st.button("💰 投资建议", key="quick_investment"):
                question = f"基于当前分析，{st.session_state.selected_stock}值得投资吗？"
                response = run_async(
                    st.session_state.rag_assistant.chat(
                        question,
                        context={'symbol': st.session_state.selected_stock}
                    )
                )
                st.session_state.chat_messages.append({"role": "user", "content": question})
                st.session_state.chat_messages.append({"role": "assistant", "content": response})
                st.rerun()

    else:
        st.warning("AI助手需要配置OpenAI API密钥")
        st.info("请在.env文件中设置: OPENAI_API_KEY=your-api-key")

# Tab 5: 新闻分析
with tabs[4]:
    st.header("📰 新闻分析")

    try:
        news_api_key = os.getenv("NEWS_API_KEY")
        if news_api_key:
            news_client = NewsAPIClient(news_api_key)


            # 异步获取新闻
            async def fetch_news():
                async with news_client:
                    return await news_client.get_stock_news(
                        st.session_state.selected_stock,
                        days_back=7
                    )


            news_data = run_async(fetch_news())

            # 处理新闻数据
            if news_data and news_data.get('status') == 'ok':
                news = news_data.get('articles', [])
                st.subheader(f"📰 {st.session_state.selected_stock} 最新新闻")

                for article in news[:5]:
                    with st.expander(f"📌 {article.get('title', 'No Title')}"):
                        col1, col2 = st.columns([3, 1])

                        with col1:
                            st.write(f"**来源**: {article.get('source', {}).get('name', 'Unknown')}")
                            st.write(f"**时间**: {article.get('publishedAt', 'Unknown')}")
                            st.write(f"**摘要**: {article.get('description', 'No description')}")
                            if article.get('url'):
                                st.markdown(f"[阅读原文]({article['url']})")

                        with col2:
                            if article.get('urlToImage'):
                                st.image(article['urlToImage'], use_container_width=True)

                # RAG增强的新闻分析
                if st.session_state.rag_manager and st.button("📊 AI新闻情绪分析", key="news_sentiment"):
                    with st.spinner("AI正在分析新闻情绪..."):
                        # 准备新闻数据
                        news_text = "\n\n".join([
                            f"标题: {article.get('title', '')}\n描述: {article.get('description', '')}"
                            for article in news[:5]
                        ])

                        analysis_prompt = f"""
                        分析以下关于{st.session_state.selected_stock}的新闻，评估：
                        1. 整体情绪倾向（积极/中性/消极）
                        2. 关键事件和影响
                        3. 对股价的潜在影响

                        新闻内容：
                        {news_text}
                        """

                        analysis = run_async(
                            st.session_state.rag_manager.intelligent_query(
                                analysis_prompt,
                                symbol=st.session_state.selected_stock
                            )
                        )

                        st.markdown("### 📊 AI新闻分析")
                        st.write(analysis)
            else:
                st.info("暂无相关新闻")
        else:
            st.warning("需要配置 NEWS_API_KEY 才能获取新闻")

    except Exception as e:
        st.warning(f"新闻获取失败: {str(e)}")

# Tab 6: 投资报告
with tabs[5]:
    st.header("📋 智能投资报告")

    if st.session_state.rag_manager:
        col1, col2 = st.columns([2, 1])

        with col1:
            if st.button("📝 生成完整投资报告", type="primary", use_container_width=True):
                with st.spinner(f"正在生成 {st.session_state.selected_stock} 的投资报告..."):
                    try:
                        report = run_async(
                            st.session_state.rag_manager.generate_investment_report(
                                st.session_state.selected_stock
                            )
                        )

                        if report['success']:
                            st.success("报告生成成功！")

                            # 显示报告各部分
                            sections = report['report']['sections']

                            st.markdown("## 📊 投资分析报告")
                            st.markdown(f"**股票代码**: {report['report']['symbol']}")
                            st.markdown(f"**生成时间**: {report['report']['generated_at']}")

                            # 公司概况
                            with st.expander("🏢 公司概况", expanded=True):
                                st.write(sections.get('overview', '暂无数据'))

                            # 财务分析
                            with st.expander("💰 财务分析", expanded=True):
                                st.write(sections.get('financial', '暂无数据'))

                            # 技术分析
                            with st.expander("📈 技术分析", expanded=True):
                                st.write(sections.get('technical', '暂无数据'))

                            # 风险评估
                            with st.expander("⚠️ 风险评估", expanded=True):
                                st.write(sections.get('risks', '暂无数据'))

                            # 投资建议
                            with st.expander("💡 投资建议", expanded=True):
                                st.write(sections.get('recommendation', '暂无数据'))

                            # 下载按钮
                            report_json = json.dumps(report['report'], ensure_ascii=False, indent=2)
                            st.download_button(
                                label="📥 下载报告 (JSON)",
                                data=report_json,
                                file_name=f"{st.session_state.selected_stock}_report_{datetime.now().strftime('%Y%m%d')}.json",
                                mime="application/json"
                            )
                        else:
                            st.error(f"报告生成失败: {report.get('error', '未知错误')}")
                    except Exception as e:
                        st.error(f"报告生成出错: {str(e)}")

        with col2:
            st.info("""
            **报告包含内容**：
            - 公司概况分析
            - 财务状况评估
            - 技术走势分析
            - 风险因素识别
            - 投资建议总结

            *基于RAG-Anything框架的多模态分析*
            """)

        # 股票对比
        st.markdown("---")
        st.subheader("📊 多股票对比分析")

        col1, col2 = st.columns([3, 1])

        with col1:
            compare_symbols = st.text_input(
                "输入要对比的股票（逗号分隔）",
                value="AAPL,MSFT,GOOGL",
                help="例如: AAPL,MSFT,GOOGL,AMZN"
            )

        with col2:
            if st.button("🔍 开始对比", key="compare_stocks"):
                symbols = [s.strip() for s in compare_symbols.split(',')]
                metrics = ["市值", "市盈率", "营收增长", "利润率", "股息率"]

                with st.spinner("正在进行对比分析..."):
                    try:
                        comparison = run_async(
                            st.session_state.rag_manager.compare_stocks(
                                symbols,
                                metrics
                            )
                        )

                        st.markdown("### 📊 股票对比结果")
                        st.write(comparison['comparison'])
                    except Exception as e:
                        st.error(f"对比分析失败: {str(e)}")

    else:
        st.warning("投资报告功能需要配置OpenAI API")
        st.info("请在.env文件中设置: OPENAI_API_KEY=your-api-key")

# 底部信息
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>
    智能股票分析助手 v3.0 | Powered by RAG-Anything Framework<br>
    数据来源: Alpha Vantage, NewsAPI | AI: OpenAI GPT-4<br>
    ⚠️ 免责声明：本工具仅供参考，不构成投资建议
    </small>
</div>
""", unsafe_allow_html=True)