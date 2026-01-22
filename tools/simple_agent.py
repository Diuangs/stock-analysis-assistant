# tools/simple_agent.py
"""
增强版简单股票分析Agent
自动获取实时数据和新闻进行智能分析
"""

import os
import asyncio
from typing import Dict, Optional, Any
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# 导入自定义模块
from data.alpha_vantage_client import AlphaVantageClient
from data.news_client import NewsAPIClient
from analysis.technical_analysis import TechnicalAnalyzer
from analysis.fundamental_analysis import FundamentalAnalyzer


class SimpleStockAgent:
    """简单但功能完整的股票分析Agent"""

    def __init__(self):
        """初始化Agent"""
        # 获取API配置
        self.openai_key = os.getenv('OPENAI_API_KEY')
        self.alpha_vantage_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        self.news_api_key = os.getenv('NEWS_API_KEY')
        base_url = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')

        # 验证API密钥
        if not self.openai_key:
            raise ValueError("未找到 OPENAI_API_KEY")
        if not self.alpha_vantage_key:
            raise ValueError("未找到 ALPHA_VANTAGE_API_KEY")

        print(f"✓ 初始化Agent - API端点: {base_url}")

        # 创建LLM
        self.llm = ChatOpenAI(
            temperature=0.7,
            model=os.getenv('LLM_MODEL', 'gemini-3-pro-preview'),
            api_key=self.openai_key,
            base_url=base_url if base_url != "https://api.openai.com/v1" else None
        )

        # 初始化分析器
        self.tech_analyzer = TechnicalAnalyzer()
        self.fund_analyzer = FundamentalAnalyzer()

        print("✓ Agent初始化成功")

    async def analyze(self, symbol: str, query: str,
                      context: Optional[Dict] = None) -> str:
        """
        智能分析股票

        Args:
            symbol: 股票代码
            query: 用户问题
            context: 可选的预加载上下文

        Returns:
            分析结果文本
        """
        try:
            print(f"\n开始分析 {symbol}...")

            # 判断需要什么类型的分析
            analysis_needed = self._determine_analysis_type(query)

            # 收集数据
            data = await self._collect_data(symbol, analysis_needed, context)

            # 生成AI分析
            analysis = await self._generate_analysis(symbol, query, data)

            return analysis

        except Exception as e:
            return self._format_error_message(symbol, str(e))

    def _determine_analysis_type(self, query: str) -> Dict[str, bool]:
        """根据查询确定需要的分析类型"""
        query_lower = query.lower()

        return {
            'price': any(word in query_lower for word in ['价格', '股价', 'price', '多少钱']),
            'technical': any(
                word in query_lower for word in ['技术', 'rsi', 'macd', '指标', 'technical', '均线', '趋势']),
            'fundamental': any(
                word in query_lower for word in ['基本面', '财务', '估值', 'pe', '市盈率', 'fundamental', '盈利']),
            'news': any(word in query_lower for word in ['新闻', '消息', 'news', '最近', '动态']),
            'comprehensive': any(word in query_lower for word in ['分析', '评估', '投资', '建议', 'analyze', '怎么样'])
        }

    async def _collect_data(self, symbol: str, analysis_needed: Dict,
                            context: Optional[Dict]) -> Dict[str, Any]:
        """收集所需数据"""
        data = {}

        # 如果有预加载的context，优先使用
        if context:
            return {
                'technical': context.get('technical'),
                'fundamental': context.get('fundamental'),
                'news': context.get('news'),
                'source': 'context'
            }

        # 否则实时获取数据
        async with AlphaVantageClient(self.alpha_vantage_key) as av_client:

            # 获取基础价格数据（几乎总是需要）
            print("  → 获取股价数据...")
            prices_df = await av_client.get_daily_prices(symbol, outputsize='compact')

            if prices_df.empty:
                raise ValueError(f"无法获取 {symbol} 的股价数据，请检查股票代码")

            current_price = float(prices_df.iloc[-1]['close'])
            prev_price = float(prices_df.iloc[-2]['close']) if len(prices_df) > 1 else current_price
            price_change = ((current_price - prev_price) / prev_price * 100) if prev_price > 0 else 0

            data['price'] = {
                'current': current_price,
                'change': price_change,
                'volume': int(prices_df.iloc[-1]['volume'])
            }

            # 技术分析
            if analysis_needed.get('technical') or analysis_needed.get('comprehensive'):
                print("  → 执行技术分析...")
                data['technical'] = await self._get_technical_analysis(av_client, symbol, prices_df)

            # 基本面分析
            if analysis_needed.get('fundamental') or analysis_needed.get('comprehensive'):
                print("  → 执行基本面分析...")
                data['fundamental'] = await self._get_fundamental_analysis(av_client, symbol)

            # 新闻分析
            if (analysis_needed.get('news') or analysis_needed.get('comprehensive')) and self.news_api_key:
                print("  → 获取新闻...")
                data['news'] = await self._get_news_analysis(symbol)

        data['source'] = 'realtime'
        return data

    async def _get_technical_analysis(self, av_client, symbol: str,
                                      prices_df) -> Dict[str, Any]:
        """获取技术分析数据"""
        try:
            # 使用技术分析器计算指标
            analyzed_df = self.tech_analyzer.analyze(prices_df)

            # 提取关键指标
            latest = analyzed_df.iloc[-1]

            tech_data = {
                'current_price': float(latest['close']),
                'rsi': float(latest['RSI']) if 'RSI' in latest and not pd.isna(latest['RSI']) else None,
                'macd': float(latest['MACD']) if 'MACD' in latest and not pd.isna(latest['MACD']) else None,
                'macd_signal': float(latest['MACD_Signal']) if 'MACD_Signal' in latest and not pd.isna(
                    latest['MACD_Signal']) else None,
                'ma20': float(latest['MA20']) if 'MA20' in latest and not pd.isna(latest['MA20']) else None,
                'ma50': float(latest['MA50']) if 'MA50' in latest and not pd.isna(latest['MA50']) else None,
            }

            # 生成交易信号
            signals = self.tech_analyzer.generate_signals(analyzed_df)
            tech_data['signal'] = signals.get('overall', 'NEUTRAL')
            tech_data['signal_strength'] = signals.get('strength', 50)

            # 趋势判断
            if tech_data['ma20'] and tech_data['ma50']:
                if tech_data['current_price'] > tech_data['ma20'] > tech_data['ma50']:
                    tech_data['trend'] = '上升趋势'
                elif tech_data['current_price'] < tech_data['ma20'] < tech_data['ma50']:
                    tech_data['trend'] = '下降趋势'
                else:
                    tech_data['trend'] = '震荡整理'
            else:
                tech_data['trend'] = '数据不足'

            # RSI状态
            if tech_data['rsi']:
                if tech_data['rsi'] > 70:
                    tech_data['rsi_status'] = '超买'
                elif tech_data['rsi'] < 30:
                    tech_data['rsi_status'] = '超卖'
                else:
                    tech_data['rsi_status'] = '正常'

            return tech_data

        except Exception as e:
            print(f"  ✗ 技术分析错误: {str(e)}")
            return {'error': str(e)}

    async def _get_fundamental_analysis(self, av_client, symbol: str) -> Dict[str, Any]:
        """获取基本面分析数据"""
        try:
            # 获取公司概况
            overview = await av_client.get_company_overview(symbol)

            if not overview:
                return {'error': '无法获取公司数据'}

            # 使用基本面分析器
            analysis = self.fund_analyzer.analyze(overview)

            # 提取关键指标
            fund_data = {
                'company_name': overview.get('Name', 'N/A'),
                'sector': overview.get('Sector', 'N/A'),
                'industry': overview.get('Industry', 'N/A'),
                'market_cap': overview.get('MarketCapitalization', 'N/A'),
            }

            # 估值指标
            if 'valuation_metrics' in analysis:
                val = analysis['valuation_metrics']
                fund_data['pe_ratio'] = val.get('pe_ratio', 'N/A')
                fund_data['pb_ratio'] = val.get('pb_ratio', 'N/A')
                fund_data['dividend_yield'] = val.get('dividend_yield', 0)

            # 盈利能力
            if 'profitability_metrics' in analysis:
                prof = analysis['profitability_metrics']
                fund_data['profit_margin'] = prof.get('profit_margin', 0)
                fund_data['roe'] = prof.get('roe', 0)
                fund_data['eps'] = prof.get('eps', 0)

            # 财务健康评估
            financial_health = self.fund_analyzer.evaluate_financial_health(
                {
                    'profit_margin': fund_data.get('profit_margin', 0),
                    'roe': fund_data.get('roe', 0),
                    'debt_to_equity': 0.5,  # 简化
                    'current_ratio': 2.0  # 简化
                },
                fund_data.get('sector', 'Technology')
            )

            fund_data['health_score'] = financial_health.get('overall_score', 50)
            fund_data['health_assessment'] = financial_health.get('overall_assessment', 'N/A')

            return fund_data

        except Exception as e:
            print(f"  ✗ 基本面分析错误: {str(e)}")
            return {'error': str(e)}

    async def _get_news_analysis(self, symbol: str) -> Dict[str, Any]:
        """获取新闻分析数据"""
        try:
            if not self.news_api_key:
                return {'error': '未配置NEWS_API_KEY'}

            async with NewsAPIClient(self.news_api_key) as news_client:
                # 获取新闻
                news_result = await news_client.get_stock_news(
                    symbol=symbol,
                    company_name="",
                    days_back=7
                )

                if news_result.get('status') == 'error':
                    return {'error': news_result.get('message', '获取新闻失败')}

                articles = news_result.get('articles', [])[:5]

                if not articles:
                    return {'error': '未找到相关新闻'}

                # 情感分析
                sentiment_result = await news_client.analyze_sentiment(articles)

                news_data = {
                    'count': len(articles),
                    'sentiment': sentiment_result.get('overall_sentiment', 'NEUTRAL'),
                    'sentiment_score': sentiment_result.get('sentiment_score', 0),
                    'positive': sentiment_result.get('positive_count', 0),
                    'negative': sentiment_result.get('negative_count', 0),
                    'recent_headlines': [
                        {
                            'title': article.get('title', ''),
                            'source': article.get('source', {}).get('name', ''),
                            'date': article.get('publishedAt', '')[:10]
                        }
                        for article in articles[:3]
                    ]
                }

                return news_data

        except Exception as e:
            print(f"  ✗ 新闻分析错误: {str(e)}")
            return {'error': str(e)}

    async def _generate_analysis(self, symbol: str, query: str,
                                 data: Dict) -> str:
        """生成AI分析报告"""
        try:
            # 构建系统提示
            system_prompt = """你是一位专业的股票投资顾问，具有深厚的金融市场经验。

你的职责：
1. 基于实时市场数据提供专业分析
2. 给出清晰、准确、有洞察力的投资建议
3. 结合技术面、基本面和市场情绪
4. 适当提醒投资风险
5. 用中文专业但易懂地回答

回答原则：
- 直接回答用户问题，不要绕弯子
- 用数据说话，引用具体数字
- 给出明确的观点和建议
- 平衡风险和机会
- 承认市场的不确定性"""

            # 构建数据上下文
            context = self._format_context(data)

            # 构建用户提示
            user_prompt = f"""
股票代码: {symbol}

=== 最新市场数据 ===
{context}

=== 用户问题 ===
{query}

请基于以上实时数据，提供专业、准确的分析和建议。
"""

            # 调用LLM
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            response = await self.llm.ainvoke(messages)

            return response.content

        except Exception as e:
            return f"生成分析时出错: {str(e)}"

    def _format_context(self, data: Dict) -> str:
        """格式化数据上下文"""
        lines = []

        # 价格信息
        if 'price' in data and data['price']:
            price = data['price']
            lines.append(f"【当前行情】")
            lines.append(f"最新价格: ${price['current']:.2f}")
            lines.append(f"日涨跌幅: {price['change']:+.2f}%")
            lines.append(f"成交量: {price['volume']:,}")
            lines.append("")

        # 技术分析
        if 'technical' in data and data['technical'] and not data['technical'].get('error'):
            tech = data['technical']
            lines.append(f"【技术分析】")

            if tech.get('rsi'):
                lines.append(f"RSI(14): {tech['rsi']:.2f} - {tech.get('rsi_status', '')}")

            if tech.get('macd') is not None and tech.get('macd_signal') is not None:
                macd_status = "看涨" if tech['macd'] > tech['macd_signal'] else "看跌"
                lines.append(f"MACD: {macd_status}")

            if tech.get('ma20') and tech.get('ma50'):
                lines.append(f"MA20: ${tech['ma20']:.2f}")
                lines.append(f"MA50: ${tech['ma50']:.2f}")

            lines.append(f"趋势: {tech.get('trend', 'N/A')}")
            lines.append(f"技术信号: {tech.get('signal', 'NEUTRAL')} (强度: {tech.get('signal_strength', 50)}%)")
            lines.append("")

        # 基本面分析
        if 'fundamental' in data and data['fundamental'] and not data['fundamental'].get('error'):
            fund = data['fundamental']
            lines.append(f"【基本面分析】")
            lines.append(f"公司: {fund.get('company_name', 'N/A')}")
            lines.append(f"行业: {fund.get('sector', 'N/A')} - {fund.get('industry', 'N/A')}")

            if fund.get('pe_ratio') != 'N/A':
                lines.append(f"市盈率(PE): {fund['pe_ratio']}")
            if fund.get('pb_ratio') != 'N/A':
                lines.append(f"市净率(PB): {fund['pb_ratio']}")

            if isinstance(fund.get('profit_margin'), (int, float)):
                lines.append(f"净利润率: {fund['profit_margin']:.1%}")
            if isinstance(fund.get('roe'), (int, float)):
                lines.append(f"ROE: {fund['roe']:.1%}")

            lines.append(f"财务评分: {fund.get('health_score', 'N/A')}/100")
            lines.append(f"财务状态: {fund.get('health_assessment', 'N/A')}")
            lines.append("")

        # 新闻情绪
        if 'news' in data and data['news'] and not data['news'].get('error'):
            news = data['news']
            lines.append(f"【市场情绪】")
            lines.append(f"新闻数量: {news['count']}篇（近7天）")
            lines.append(f"整体情绪: {news['sentiment']}")
            lines.append(f"情绪分值: {news['sentiment_score']:.2f}")
            lines.append(f"正面/负面: {news['positive']}/{news['negative']}")

            if news.get('recent_headlines'):
                lines.append("最新标题:")
                for headline in news['recent_headlines'][:2]:
                    lines.append(f"  • {headline['title'][:50]}...")
            lines.append("")

        # 数据来源
        if data.get('source'):
            source_text = "实时数据" if data['source'] == 'realtime' else "缓存数据"
            lines.append(f"数据来源: {source_text}")
            lines.append(f"更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        return "\n".join(lines)

    def _format_error_message(self, symbol: str, error: str) -> str:
        """格式化错误消息"""
        return f"""
抱歉，在分析 {symbol} 时遇到了问题：

错误信息: {error}

可能的原因：
• API密钥配置错误或额度不足
• 股票代码输入错误（请使用美股代码）
• 网络连接问题
• API服务暂时不可用

建议：
1. 检查 .env 文件中的 API 密钥
2. 确认股票代码正确（如 AAPL, MSFT, GOOGL）
3. 稍后重试

如需帮助，请查看项目文档或联系技术支持。
"""


# 为了兼容性，添加pandas导入
import pandas as pd


# 测试函数
async def test_simple_agent():
    """测试简单Agent"""
    from dotenv import load_dotenv

    load_dotenv()

    agent = SimpleStockAgent()

    test_cases = [
        ("AAPL", "苹果公司现在的股价是多少？"),
        ("MSFT", "微软的技术面表现如何？"),
        ("GOOGL", "谷歌值得投资吗？请给我一个全面的分析"),
    ]

    for symbol, query in test_cases:
        print("\n" + "=" * 60)
        print(f"测试查询: {symbol} - {query}")
        print("=" * 60)

        result = await agent.analyze(symbol, query)
        print(result)

        # 避免API限流
        await asyncio.sleep(15)


if __name__ == "__main__":
    asyncio.run(test_simple_agent())