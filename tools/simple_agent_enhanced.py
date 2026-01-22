# tools/simple_agent_enhanced.py
"""
增强版股票分析Agent
集成实时数据获取和分析功能
"""

import os
import sys
from typing import Dict, Optional, List, Any
from datetime import datetime, timedelta
from pathlib import Path
import asyncio
import json

# 添加项目根目录到系统路径
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# 导入自定义模块
from data.alpha_vantage_client import AlphaVantageClient
from data.news_client import NewsAPIClient
from analysis.technical_analysis import TechnicalAnalyzer
from analysis.fundamental_analysis_enhanced import EnhancedFundamentalAnalyzer


class EnhancedStockAgent:
    """增强版股票分析Agent - 集成实时数据"""

    def __init__(self):
        """初始化Agent"""
        # 获取API配置
        self.openai_key = os.getenv('OPENAI_API_KEY')
        self.alpha_vantage_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        self.news_api_key = os.getenv('NEWS_API_KEY')
        
        base_url = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')
        
        # 验证必要的API密钥
        if not self.openai_key:
            raise ValueError("未找到 OPENAI_API_KEY，请在 .env 文件中配置")
        if not self.alpha_vantage_key:
            raise ValueError("未找到 ALPHA_VANTAGE_API_KEY，请在 .env 文件中配置")
        if not self.news_api_key:
            print("警告: 未找到 NEWS_API_KEY，新闻功能将不可用")
        
        print(f"初始化Agent - API端点: {base_url}")
        
        # 创建LLM
        self.llm = ChatOpenAI(
            temperature=0.7,
            model=os.getenv('LLM_MODEL', 'gpt-3.5-turbo'),
            api_key=self.openai_key,
            base_url=base_url if base_url != "https://api.openai.com/v1" else None
        )
        
        # 初始化数据客户端
        self.av_client = None
        self.news_client = None
        self.tech_analyzer = TechnicalAnalyzer()
        self.fund_analyzer = None
        
        print("✅ Agent初始化成功")
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        self.av_client = AlphaVantageClient(self.alpha_vantage_key)
        self.fund_analyzer = EnhancedFundamentalAnalyzer(self.alpha_vantage_key)
        if self.news_api_key:
            self.news_client = NewsAPIClient(self.news_api_key)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器退出"""
        if self.av_client and self.av_client.session:
            await self.av_client.session.close()
        if self.fund_analyzer and hasattr(self.fund_analyzer, 'av_client'):
            if self.fund_analyzer.av_client and self.fund_analyzer.av_client.session:
                await self.fund_analyzer.av_client.session.close()
        if self.news_client and self.news_client.session:
            await self.news_client.session.close()

    async def analyze(self, symbol: str, query: str, 
                      analysis_type: str = 'comprehensive',
                      include_news: bool = True) -> Dict[str, Any]:
        """
        分析股票
        
        Args:
            symbol: 股票代码
            query: 用户问题
            analysis_type: 分析类型 ('technical', 'fundamental', 'news', 'comprehensive')
            include_news: 是否包含新闻分析
            
        Returns:
            分析结果字典
        """
        try:
            print(f"\n开始分析 {symbol}...")
            result = {
                'symbol': symbol,
                'query': query,
                'timestamp': datetime.now().isoformat(),
                'data': {},
                'analysis': '',
                'error': None
            }
            
            # 根据分析类型收集数据
            if analysis_type in ['technical', 'comprehensive']:
                print("正在进行技术分析...")
                result['data']['technical'] = await self._get_technical_data(symbol)
            
            if analysis_type in ['fundamental', 'comprehensive']:
                print("正在进行基本面分析...")
                result['data']['fundamental'] = await self._get_fundamental_data(symbol)
            
            if include_news and analysis_type in ['news', 'comprehensive']:
                if self.news_client:
                    print("正在获取相关新闻...")
                    result['data']['news'] = await self._get_news_data(symbol)
            
            # 生成综合分析
            print("正在生成AI分析报告...")
            result['analysis'] = await self._generate_analysis(
                symbol, query, result['data']
            )
            
            return result
            
        except Exception as e:
            error_msg = f"分析过程中出错: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                'symbol': symbol,
                'query': query,
                'timestamp': datetime.now().isoformat(),
                'data': {},
                'analysis': self._get_error_message(symbol, str(e)),
                'error': str(e)
            }
    
    async def _get_technical_data(self, symbol: str) -> Dict[str, Any]:
        """获取技术分析数据"""
        try:
            if not self.av_client:
                self.av_client = AlphaVantageClient(self.alpha_vantage_key)
            
            # 获取股价数据
            print(f"  - 获取 {symbol} 的股价数据...")
            daily_prices = await self.av_client.get_daily_prices(symbol, outputsize='compact')
            
            if daily_prices.empty:
                print(f"  ⚠️ 无法获取 {symbol} 的股价数据")
                return {'error': '无法获取股价数据'}
            
            # 计算技术指标
            print(f"  - 计算技术指标...")
            
            # RSI
            rsi_data = await self.av_client.get_rsi(symbol)
            current_rsi = None
            if not rsi_data.empty:
                current_rsi = float(rsi_data.iloc[-1]['rsi'])
            
            # MACD
            macd_data = await self.av_client.get_macd(symbol)
            macd_signal = None
            if not macd_data.empty:
                latest_macd = macd_data.iloc[-1]
                macd_value = float(latest_macd.get('MACD', 0))
                signal_value = float(latest_macd.get('MACD_Signal', 0))
                if macd_value > signal_value:
                    macd_signal = '买入信号'
                else:
                    macd_signal = '卖出信号'
            
            # 移动平均线
            sma20_data = await self.av_client.get_sma(symbol, time_period=20)
            sma50_data = await self.av_client.get_sma(symbol, time_period=50)
            
            current_price = float(daily_prices.iloc[-1]['close'])
            sma20 = float(sma20_data.iloc[-1].values[0]) if not sma20_data.empty else None
            sma50 = float(sma50_data.iloc[-1].values[0]) if not sma50_data.empty else None
            
            # 价格变化
            price_change_1d = 0
            price_change_5d = 0
            price_change_1m = 0
            
            if len(daily_prices) > 1:
                price_change_1d = ((current_price - float(daily_prices.iloc[-2]['close'])) / 
                                  float(daily_prices.iloc[-2]['close']) * 100)
            if len(daily_prices) > 5:
                price_change_5d = ((current_price - float(daily_prices.iloc[-6]['close'])) / 
                                  float(daily_prices.iloc[-6]['close']) * 100)
            if len(daily_prices) > 22:
                price_change_1m = ((current_price - float(daily_prices.iloc[-23]['close'])) / 
                                  float(daily_prices.iloc[-23]['close']) * 100)
            
            # 成交量分析
            current_volume = int(daily_prices.iloc[-1]['volume'])
            avg_volume = int(daily_prices['volume'].tail(20).mean())
            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
            
            # 支撑位和阻力位
            support = float(daily_prices['low'].tail(20).min())
            resistance = float(daily_prices['high'].tail(20).max())
            
            # 趋势判断
            trend = self._determine_trend(daily_prices)
            
            technical_data = {
                'current_price': current_price,
                'price_change_1d': round(price_change_1d, 2),
                'price_change_5d': round(price_change_5d, 2),
                'price_change_1m': round(price_change_1m, 2),
                'rsi': round(current_rsi, 2) if current_rsi else None,
                'rsi_signal': self._interpret_rsi(current_rsi),
                'macd_signal': macd_signal,
                'sma20': round(sma20, 2) if sma20 else None,
                'sma50': round(sma50, 2) if sma50 else None,
                'ma_signal': self._interpret_ma(current_price, sma20, sma50),
                'volume': current_volume,
                'avg_volume': avg_volume,
                'volume_ratio': round(volume_ratio, 2),
                'volume_signal': '放量' if volume_ratio > 1.5 else '缩量' if volume_ratio < 0.5 else '正常',
                'support': round(support, 2),
                'resistance': round(resistance, 2),
                'trend': trend,
                'technical_rating': self._calculate_technical_rating(
                    current_rsi, macd_signal, current_price, sma20, sma50
                )
            }
            
            return technical_data
            
        except Exception as e:
            print(f"  ❌ 技术分析错误: {str(e)}")
            return {'error': str(e)}
    
    async def _get_fundamental_data(self, symbol: str) -> Dict[str, Any]:
        """获取基本面数据"""
        try:
            if not self.fund_analyzer:
                self.fund_analyzer = EnhancedFundamentalAnalyzer(self.alpha_vantage_key)
            
            # 使用增强版基本面分析器
            result = await self.fund_analyzer.analyze_stock(symbol)
            
            # 提取关键数据
            fundamental_data = {
                'company_name': result.get('company_name', 'N/A'),
                'sector': result.get('sector', 'N/A'),
                'industry': result.get('industry', 'N/A'),
                'score': result.get('score', 0),
                'recommendation': result.get('recommendation', 'N/A'),
                'metrics': result.get('metrics', {})
            }
            
            # 添加关键指标摘要
            if 'metrics' in result:
                metrics = result['metrics']
                
                # 估值指标摘要
                if 'valuation' in metrics:
                    val = metrics['valuation']
                    fundamental_data['pe_ratio'] = val.get('pe_ratio', 'N/A')
                    fundamental_data['pb_ratio'] = val.get('pb_ratio', 'N/A')
                    fundamental_data['market_cap'] = val.get('market_cap', 'N/A')
                    fundamental_data['valuation_status'] = self._summarize_valuation(val)
                
                # 盈利能力摘要
                if 'profitability' in metrics:
                    prof = metrics['profitability']
                    fundamental_data['profit_margin'] = prof.get('profit_margin_str', 'N/A')
                    fundamental_data['roe'] = prof.get('roe_str', 'N/A')
                    fundamental_data['eps'] = prof.get('eps_str', 'N/A')
                
                # 财务健康度摘要
                if 'financial_health' in metrics:
                    health = metrics['financial_health']
                    fundamental_data['current_ratio'] = health.get('current_ratio', 'N/A')
                    fundamental_data['debt_to_equity'] = health.get('debt_to_equity', 'N/A')
                    fundamental_data['financial_status'] = self._summarize_financial_health(health)
                
                # 成长性摘要
                if 'growth' in metrics:
                    growth = metrics['growth']
                    fundamental_data['revenue_growth'] = growth.get('revenue_growth_str', 'N/A')
                    fundamental_data['growth_status'] = growth.get('growth_status', 'N/A')
            
            return fundamental_data
            
        except Exception as e:
            print(f"  ❌ 基本面分析错误: {str(e)}")
            return {'error': str(e)}
    
    async def _get_news_data(self, symbol: str) -> Dict[str, Any]:
        """获取新闻数据"""
        try:
            if not self.news_client:
                if not self.news_api_key:
                    return {'error': '未配置NEWS_API_KEY'}
                self.news_client = NewsAPIClient(self.news_api_key)
            
            # 获取公司名称（用于更好的新闻搜索）
            company_name = None
            if self.av_client:
                overview = await self.av_client.get_company_overview(symbol)
                if overview:
                    company_name = overview.get('Name')
            
            # 获取新闻
            news_result = await self.news_client.get_stock_news(
                symbol=symbol,
                company_name=company_name,
                days_back=7
            )
            
            if news_result.get('status') == 'error':
                return {'error': news_result.get('message', '获取新闻失败')}
            
            articles = news_result.get('articles', [])[:10]  # 最多10条新闻
            
            # 分析新闻情绪
            news_sentiments = []
            for article in articles:
                sentiment = await self.news_client.analyze_sentiment(article)
                news_sentiments.append(sentiment)
            
            # 计算整体情绪
            if news_sentiments:
                avg_sentiment = sum(s['score'] for s in news_sentiments) / len(news_sentiments)
                overall_sentiment = 'positive' if avg_sentiment > 0.1 else 'negative' if avg_sentiment < -0.1 else 'neutral'
            else:
                avg_sentiment = 0
                overall_sentiment = 'neutral'
            
            # 提取关键主题
            key_topics = await self.news_client.extract_key_topics(articles) if articles else []
            
            news_data = {
                'article_count': len(articles),
                'avg_sentiment': round(avg_sentiment, 3),
                'overall_sentiment': overall_sentiment,
                'key_topics': key_topics[:5],  # 前5个主题
                'recent_articles': [
                    {
                        'title': article.get('title', ''),
                        'source': article.get('source', {}).get('name', 'Unknown'),
                        'published_at': article.get('publishedAt', ''),
                        'sentiment': news_sentiments[i]['label'] if i < len(news_sentiments) else 'neutral',
                        'url': article.get('url', '')
                    }
                    for i, article in enumerate(articles[:5])  # 前5条新闻
                ]
            }
            
            return news_data
            
        except Exception as e:
            print(f"  ❌ 新闻分析错误: {str(e)}")
            return {'error': str(e)}
    
    async def _generate_analysis(self, symbol: str, query: str, data: Dict) -> str:
        """生成AI分析报告"""
        try:
            # 构建系统提示
            system_prompt = """你是一个专业的股票分析师，具有丰富的金融市场经验。你的任务是：
1. 基于提供的实时数据进行专业分析
2. 给出清晰、准确、有洞察力的投资建议
3. 平衡技术面、基本面和市场情绪的分析
4. 适当提醒投资风险
5. 用中文回答，语言专业但易懂

分析框架：
- 首先回答用户的具体问题
- 然后提供数据支撑的分析
- 最后给出明确的结论和建议"""

            # 构建数据上下文
            data_context = self._format_data_context(data)
            
            # 构建用户提示
            user_prompt = f"""
股票代码: {symbol}

=== 实时市场数据 ===
{data_context}

=== 用户问题 ===
{query}

请基于以上实时数据，提供专业的分析和建议。
要求：
1. 直接回答用户问题
2. 结合数据给出具体分析
3. 提供明确的投资建议
4. 提示相关风险
"""

            # 调用LLM
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]
            
            response = await self.llm.ainvoke(messages)
            
            return response.content
            
        except Exception as e:
            return f"生成分析报告时出错: {str(e)}"
    
    def _format_data_context(self, data: Dict) -> str:
        """格式化数据上下文"""
        context_parts = []
        
        # 技术分析数据
        if 'technical' in data and not data['technical'].get('error'):
            tech = data['technical']
            context_parts.append("【技术分析】")
            context_parts.append(f"当前价格: ${tech.get('current_price', 'N/A')}")
            context_parts.append(f"1日涨跌: {tech.get('price_change_1d', 'N/A')}%")
            context_parts.append(f"5日涨跌: {tech.get('price_change_5d', 'N/A')}%")
            context_parts.append(f"月度涨跌: {tech.get('price_change_1m', 'N/A')}%")
            
            if tech.get('rsi'):
                context_parts.append(f"RSI(14): {tech['rsi']} ({tech.get('rsi_signal', '')})")
            if tech.get('macd_signal'):
                context_parts.append(f"MACD: {tech['macd_signal']}")
            if tech.get('ma_signal'):
                context_parts.append(f"均线信号: {tech['ma_signal']}")
            
            context_parts.append(f"成交量比率: {tech.get('volume_ratio', 'N/A')} ({tech.get('volume_signal', '')})")
            context_parts.append(f"支撑位: ${tech.get('support', 'N/A')}")
            context_parts.append(f"阻力位: ${tech.get('resistance', 'N/A')}")
            context_parts.append(f"趋势: {tech.get('trend', 'N/A')}")
            context_parts.append(f"技术评级: {tech.get('technical_rating', 'N/A')}")
            context_parts.append("")
        
        # 基本面数据
        if 'fundamental' in data and not data['fundamental'].get('error'):
            fund = data['fundamental']
            context_parts.append("【基本面分析】")
            context_parts.append(f"公司: {fund.get('company_name', 'N/A')}")
            context_parts.append(f"行业: {fund.get('sector', 'N/A')} - {fund.get('industry', 'N/A')}")
            context_parts.append(f"基本面评分: {fund.get('score', 'N/A')}/100")
            context_parts.append(f"投资建议: {fund.get('recommendation', 'N/A')}")
            
            if fund.get('pe_ratio') != 'N/A':
                context_parts.append(f"市盈率: {fund['pe_ratio']}")
            if fund.get('pb_ratio') != 'N/A':
                context_parts.append(f"市净率: {fund['pb_ratio']}")
            if fund.get('market_cap') != 'N/A':
                context_parts.append(f"市值: {fund['market_cap']}")
            if fund.get('profit_margin') != 'N/A':
                context_parts.append(f"净利润率: {fund['profit_margin']}")
            if fund.get('roe') != 'N/A':
                context_parts.append(f"ROE: {fund['roe']}")
            if fund.get('revenue_growth') != 'N/A':
                context_parts.append(f"营收增长: {fund['revenue_growth']}")
            
            context_parts.append(f"估值状态: {fund.get('valuation_status', 'N/A')}")
            context_parts.append(f"财务状态: {fund.get('financial_status', 'N/A')}")
            context_parts.append("")
        
        # 新闻数据
        if 'news' in data and not data['news'].get('error'):
            news = data['news']
            context_parts.append("【市场情绪】")
            context_parts.append(f"新闻数量: {news.get('article_count', 0)}篇（过去7天）")
            context_parts.append(f"整体情绪: {news.get('overall_sentiment', 'neutral')}")
            context_parts.append(f"情绪分值: {news.get('avg_sentiment', 0)}")
            
            if news.get('key_topics'):
                context_parts.append(f"关键主题: {', '.join(news['key_topics'])}")
            
            if news.get('recent_articles'):
                context_parts.append("近期重要新闻:")
                for article in news['recent_articles'][:3]:
                    context_parts.append(f"  - {article['title']} ({article['sentiment']})")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def _determine_trend(self, prices: Any) -> str:
        """判断价格趋势"""
        if len(prices) < 20:
            return "数据不足"
        
        # 计算短期和长期均线
        ma5 = prices['close'].tail(5).mean()
        ma20 = prices['close'].tail(20).mean()
        
        current_price = prices.iloc[-1]['close']
        
        if current_price > ma5 > ma20:
            return "上升趋势"
        elif current_price < ma5 < ma20:
            return "下降趋势"
        else:
            return "震荡整理"
    
    def _interpret_rsi(self, rsi: Optional[float]) -> str:
        """解释RSI指标"""
        if not rsi:
            return "N/A"
        
        if rsi > 70:
            return "超买"
        elif rsi < 30:
            return "超卖"
        else:
            return "正常"
    
    def _interpret_ma(self, price: float, ma20: Optional[float], ma50: Optional[float]) -> str:
        """解释均线信号"""
        if not ma20 or not ma50:
            return "N/A"
        
        if price > ma20 > ma50:
            return "强势"
        elif price < ma20 < ma50:
            return "弱势"
        else:
            return "中性"
    
    def _calculate_technical_rating(self, rsi: Optional[float], macd: Optional[str], 
                                   price: float, ma20: Optional[float], ma50: Optional[float]) -> str:
        """计算技术评级"""
        score = 0
        total = 0
        
        # RSI评分
        if rsi:
            total += 1
            if 30 < rsi < 70:
                score += 0.5
            elif rsi <= 30:
                score += 1  # 超卖，可能反弹
            # 超买不加分
        
        # MACD评分
        if macd:
            total += 1
            if macd == '买入信号':
                score += 1
        
        # 均线评分
        if ma20 and ma50:
            total += 1
            if price > ma20 > ma50:
                score += 1
            elif price > ma20 or price > ma50:
                score += 0.5
        
        if total == 0:
            return "N/A"
        
        rating_score = score / total
        
        if rating_score >= 0.7:
            return "强烈买入"
        elif rating_score >= 0.5:
            return "买入"
        elif rating_score >= 0.3:
            return "持有"
        else:
            return "卖出"
    
    def _summarize_valuation(self, valuation: Dict) -> str:
        """总结估值状态"""
        statuses = []
        
        if valuation.get('pe_status') and valuation['pe_status'] != 'N/A':
            statuses.append(f"PE{valuation['pe_status']}")
        if valuation.get('pb_status') and valuation['pb_status'] != 'N/A':
            statuses.append(f"PB{valuation['pb_status']}")
        if valuation.get('peg_status') and valuation['peg_status'] != 'N/A':
            statuses.append(f"PEG{valuation['peg_status']}")
        
        if not statuses:
            return "数据不足"
        
        # 判断整体估值
        undervalued = sum(1 for s in statuses if '低估' in s)
        overvalued = sum(1 for s in statuses if '高估' in s)
        
        if undervalued > overvalued:
            return "整体低估"
        elif overvalued > undervalued:
            return "整体高估"
        else:
            return "估值合理"
    
    def _summarize_financial_health(self, health: Dict) -> str:
        """总结财务健康状态"""
        indicators = []
        
        if health.get('liquidity_status'):
            indicators.append(health['liquidity_status'])
        if health.get('debt_status'):
            indicators.append(health['debt_status'])
        
        if not indicators:
            return "数据不足"
        
        if all('优秀' in i or '低' in i for i in indicators):
            return "财务健康"
        elif any('警告' in i or '高负债' in i for i in indicators):
            return "财务风险"
        else:
            return "财务稳健"
    
    def _get_error_message(self, symbol: str, error: str) -> str:
        """生成错误消息"""
        return f"""
抱歉，在分析 {symbol} 时遇到了技术问题。

错误信息: {error}

可能的原因：
1. API密钥配置错误或额度不足
2. 股票代码不正确
3. 网络连接问题
4. API服务暂时不可用

建议：
1. 检查 .env 文件中的API密钥配置
2. 确认股票代码正确（美股代码）
3. 稍后重试

如果问题持续，请联系技术支持。
"""


# 测试函数
async def test_enhanced_agent():
    """测试增强版Agent"""
    from dotenv import load_dotenv
    
    load_dotenv()
    
    async with EnhancedStockAgent() as agent:
        # 测试不同类型的查询
        test_queries = [
            ("AAPL", "请分析苹果公司的投资价值"),
            ("MSFT", "微软的技术面表现如何？"),
            ("GOOGL", "谷歌的基本面情况怎么样？")
        ]
        
        for symbol, query in test_queries:
            print("\n" + "=" * 60)
            print(f"测试查询: {symbol} - {query}")
            print("=" * 60)
            
            result = await agent.analyze(
                symbol=symbol,
                query=query,
                analysis_type='comprehensive',
                include_news=True
            )
            
            # 打印结果
            print(f"\n时间戳: {result['timestamp']}")
            print(f"股票代码: {result['symbol']}")
            print(f"用户问题: {result['query']}")
            
            if result['error']:
                print(f"错误: {result['error']}")
            else:
                print("\n收集到的数据:")
                for data_type, data in result['data'].items():
                    if not data.get('error'):
                        print(f"  ✓ {data_type}")
                    else:
                        print(f"  ✗ {data_type}: {data['error']}")
                
                print("\n=== AI分析报告 ===")
                print(result['analysis'])
            
            # 等待一下避免API限流
            await asyncio.sleep(15)


if __name__ == "__main__":
    asyncio.run(test_enhanced_agent())
