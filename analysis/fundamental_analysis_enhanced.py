# analysis/fundamental_analysis_enhanced.py
"""
增强版基本面分析模块
集成Alpha Vantage API实时数据获取和分析
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import asyncio
import sys
from pathlib import Path

# 添加项目根目录到系统路径
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from data.alpha_vantage_client import AlphaVantageClient


class EnhancedFundamentalAnalyzer:
    """增强版基本面分析器 - 集成实时数据获取"""

    def __init__(self, api_key: str):
        """
        初始化增强版基本面分析器
        
        Args:
            api_key: Alpha Vantage API密钥
        """
        self.api_key = api_key
        self.av_client = None
        self.metrics = {}
        self.company_data = {}
        
    async def __aenter__(self):
        """异步上下文管理器入口"""
        self.av_client = AlphaVantageClient(self.api_key)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器退出"""
        if self.av_client and self.av_client.session:
            await self.av_client.session.close()

    async def analyze_stock(self, symbol: str) -> Dict[str, Any]:
        """
        完整的股票基本面分析
        
        Args:
            symbol: 股票代码
            
        Returns:
            包含所有基本面指标的字典
        """
        try:
            # 1. 获取公司概况数据
            print(f"正在获取 {symbol} 的公司概况...")
            company_overview = await self._get_company_overview(symbol)
            
            # 2. 获取财报数据
            print(f"正在获取 {symbol} 的财报数据...")
            earnings_data = await self._get_earnings_data(symbol)
            
            # 3. 获取股价数据（用于计算市盈率等）
            print(f"正在获取 {symbol} 的股价数据...")
            price_data = await self._get_price_data(symbol)
            
            # 4. 计算所有基本面指标
            print(f"正在计算 {symbol} 的基本面指标...")
            fundamental_metrics = self._calculate_all_metrics(
                company_overview, 
                earnings_data, 
                price_data
            )
            
            # 5. 生成评分和建议
            print(f"正在生成 {symbol} 的评分和建议...")
            score, recommendation = self._generate_score_and_recommendation(fundamental_metrics)
            
            # 6. 组合所有结果
            result = {
                'symbol': symbol,
                'company_name': company_overview.get('Name', 'N/A'),
                'sector': company_overview.get('Sector', 'N/A'),
                'industry': company_overview.get('Industry', 'N/A'),
                'current_price': price_data.get('current_price', 0),
                'metrics': fundamental_metrics,
                'score': score,
                'recommendation': recommendation,
                'last_updated': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            print(f"分析 {symbol} 时发生错误: {str(e)}")
            return self._get_error_result(symbol, str(e))

    async def _get_company_overview(self, symbol: str) -> Dict:
        """获取公司概况数据"""
        if not self.av_client:
            self.av_client = AlphaVantageClient(self.api_key)
            
        overview = await self.av_client.get_company_overview(symbol)
        
        # 如果获取失败，返回默认值
        if not overview:
            print(f"警告: 无法获取 {symbol} 的公司概况数据")
            return self._get_default_overview(symbol)
            
        return overview

    async def _get_earnings_data(self, symbol: str) -> List[Dict]:
        """获取财报数据"""
        if not self.av_client:
            self.av_client = AlphaVantageClient(self.api_key)
            
        earnings = await self.av_client.get_earnings(symbol)
        
        if not earnings:
            print(f"警告: 无法获取 {symbol} 的财报数据")
            return []
            
        return earnings

    async def _get_price_data(self, symbol: str) -> Dict:
        """获取股价数据"""
        if not self.av_client:
            self.av_client = AlphaVantageClient(self.api_key)
            
        # 获取日线数据
        daily_prices = await self.av_client.get_daily_prices(symbol, outputsize='compact')
        
        if daily_prices.empty:
            print(f"警告: 无法获取 {symbol} 的股价数据")
            return {'current_price': 0, 'price_change': 0}
        
        # 获取最新价格和价格变化
        current_price = daily_prices.iloc[-1]['close']
        prev_price = daily_prices.iloc[-2]['close'] if len(daily_prices) > 1 else current_price
        price_change = ((current_price - prev_price) / prev_price * 100) if prev_price > 0 else 0
        
        # 计算52周高低
        year_data = daily_prices.tail(252) if len(daily_prices) > 252 else daily_prices
        week52_high = year_data['high'].max()
        week52_low = year_data['low'].min()
        
        return {
            'current_price': float(current_price),
            'price_change': float(price_change),
            'week52_high': float(week52_high),
            'week52_low': float(week52_low),
            'volume': int(daily_prices.iloc[-1]['volume'])
        }

    def _calculate_all_metrics(self, overview: Dict, earnings: List[Dict], price_data: Dict) -> Dict:
        """计算所有基本面指标"""
        metrics = {}
        
        # 1. 估值指标
        metrics['valuation'] = self._calculate_valuation_metrics(overview, price_data)
        
        # 2. 盈利能力指标
        metrics['profitability'] = self._calculate_profitability_metrics(overview, earnings)
        
        # 3. 财务健康度指标
        metrics['financial_health'] = self._calculate_financial_health_metrics(overview)
        
        # 4. 成长性指标
        metrics['growth'] = self._calculate_growth_metrics(overview, earnings)
        
        # 5. 效率指标
        metrics['efficiency'] = self._calculate_efficiency_metrics(overview)
        
        # 6. 股息指标
        metrics['dividend'] = self._calculate_dividend_metrics(overview, price_data)
        
        return metrics

    def _calculate_valuation_metrics(self, overview: Dict, price_data: Dict) -> Dict:
        """计算估值指标"""
        metrics = {}
        
        # 市盈率 (P/E Ratio)
        pe_ratio = overview.get('PERatio', 'N/A')
        if pe_ratio != 'N/A' and pe_ratio != 'None':
            try:
                metrics['pe_ratio'] = float(pe_ratio)
                # 评估PE是否合理
                if metrics['pe_ratio'] < 15:
                    metrics['pe_status'] = '低估'
                elif metrics['pe_ratio'] < 25:
                    metrics['pe_status'] = '合理'
                else:
                    metrics['pe_status'] = '高估'
            except:
                metrics['pe_ratio'] = 'N/A'
                metrics['pe_status'] = 'N/A'
        else:
            metrics['pe_ratio'] = 'N/A'
            metrics['pe_status'] = 'N/A'
        
        # 市净率 (P/B Ratio)
        pb_ratio = overview.get('PriceToBookRatio', 'N/A')
        if pb_ratio != 'N/A' and pb_ratio != 'None':
            try:
                metrics['pb_ratio'] = float(pb_ratio)
                if metrics['pb_ratio'] < 1:
                    metrics['pb_status'] = '低估'
                elif metrics['pb_ratio'] < 3:
                    metrics['pb_status'] = '合理'
                else:
                    metrics['pb_status'] = '高估'
            except:
                metrics['pb_ratio'] = 'N/A'
                metrics['pb_status'] = 'N/A'
        else:
            metrics['pb_ratio'] = 'N/A'
            metrics['pb_status'] = 'N/A'
        
        # PEG比率
        peg_ratio = overview.get('PEGRatio', 'N/A')
        if peg_ratio != 'N/A' and peg_ratio != 'None':
            try:
                metrics['peg_ratio'] = float(peg_ratio)
                if metrics['peg_ratio'] < 1:
                    metrics['peg_status'] = '低估'
                elif metrics['peg_ratio'] < 2:
                    metrics['peg_status'] = '合理'
                else:
                    metrics['peg_status'] = '高估'
            except:
                metrics['peg_ratio'] = 'N/A'
                metrics['peg_status'] = 'N/A'
        else:
            metrics['peg_ratio'] = 'N/A'
            metrics['peg_status'] = 'N/A'
        
        # 市值
        market_cap = overview.get('MarketCapitalization', 'N/A')
        if market_cap != 'N/A' and market_cap != 'None':
            try:
                market_cap_value = float(market_cap)
                if market_cap_value > 1e12:
                    metrics['market_cap'] = f"${market_cap_value/1e12:.2f}万亿"
                    metrics['company_size'] = '超大型'
                elif market_cap_value > 1e11:
                    metrics['market_cap'] = f"${market_cap_value/1e9:.0f}亿"
                    metrics['company_size'] = '大型'
                elif market_cap_value > 1e10:
                    metrics['market_cap'] = f"${market_cap_value/1e9:.0f}亿"
                    metrics['company_size'] = '中型'
                else:
                    metrics['market_cap'] = f"${market_cap_value/1e9:.1f}亿"
                    metrics['company_size'] = '小型'
            except:
                metrics['market_cap'] = 'N/A'
                metrics['company_size'] = 'N/A'
        else:
            metrics['market_cap'] = 'N/A'
            metrics['company_size'] = 'N/A'
        
        # EV/EBITDA
        ev_to_ebitda = overview.get('EVToEBITDA', 'N/A')
        if ev_to_ebitda != 'N/A' and ev_to_ebitda != 'None':
            try:
                metrics['ev_to_ebitda'] = float(ev_to_ebitda)
            except:
                metrics['ev_to_ebitda'] = 'N/A'
        else:
            metrics['ev_to_ebitda'] = 'N/A'
        
        return metrics

    def _calculate_profitability_metrics(self, overview: Dict, earnings: List[Dict]) -> Dict:
        """计算盈利能力指标"""
        metrics = {}
        
        # 净利润率
        profit_margin = overview.get('ProfitMargin', 'N/A')
        if profit_margin != 'N/A' and profit_margin != 'None':
            try:
                metrics['profit_margin'] = float(profit_margin) * 100
                metrics['profit_margin_str'] = f"{metrics['profit_margin']:.2f}%"
            except:
                metrics['profit_margin'] = 'N/A'
                metrics['profit_margin_str'] = 'N/A'
        else:
            metrics['profit_margin'] = 'N/A'
            metrics['profit_margin_str'] = 'N/A'
        
        # 毛利率
        gross_margin = overview.get('GrossProfitTTM', 'N/A')
        revenue = overview.get('RevenueTTM', 'N/A')
        if gross_margin != 'N/A' and revenue != 'N/A' and gross_margin != 'None' and revenue != 'None':
            try:
                gross_margin_value = float(gross_margin)
                revenue_value = float(revenue)
                if revenue_value > 0:
                    metrics['gross_margin'] = (gross_margin_value / revenue_value) * 100
                    metrics['gross_margin_str'] = f"{metrics['gross_margin']:.2f}%"
                else:
                    metrics['gross_margin'] = 'N/A'
                    metrics['gross_margin_str'] = 'N/A'
            except:
                metrics['gross_margin'] = 'N/A'
                metrics['gross_margin_str'] = 'N/A'
        else:
            metrics['gross_margin'] = 'N/A'
            metrics['gross_margin_str'] = 'N/A'
        
        # ROE (股东权益回报率)
        roe = overview.get('ReturnOnEquityTTM', 'N/A')
        if roe != 'N/A' and roe != 'None':
            try:
                metrics['roe'] = float(roe) * 100
                metrics['roe_str'] = f"{metrics['roe']:.2f}%"
                if metrics['roe'] > 20:
                    metrics['roe_status'] = '优秀'
                elif metrics['roe'] > 10:
                    metrics['roe_status'] = '良好'
                else:
                    metrics['roe_status'] = '一般'
            except:
                metrics['roe'] = 'N/A'
                metrics['roe_str'] = 'N/A'
                metrics['roe_status'] = 'N/A'
        else:
            metrics['roe'] = 'N/A'
            metrics['roe_str'] = 'N/A'
            metrics['roe_status'] = 'N/A'
        
        # ROA (资产回报率)
        roa = overview.get('ReturnOnAssetsTTM', 'N/A')
        if roa != 'N/A' and roa != 'None':
            try:
                metrics['roa'] = float(roa) * 100
                metrics['roa_str'] = f"{metrics['roa']:.2f}%"
            except:
                metrics['roa'] = 'N/A'
                metrics['roa_str'] = 'N/A'
        else:
            metrics['roa'] = 'N/A'
            metrics['roa_str'] = 'N/A'
        
        # 每股收益 (EPS)
        eps = overview.get('EPS', 'N/A')
        if eps != 'N/A' and eps != 'None':
            try:
                metrics['eps'] = float(eps)
                metrics['eps_str'] = f"${metrics['eps']:.2f}"
            except:
                metrics['eps'] = 'N/A'
                metrics['eps_str'] = 'N/A'
        else:
            metrics['eps'] = 'N/A'
            metrics['eps_str'] = 'N/A'
        
        return metrics

    def _calculate_financial_health_metrics(self, overview: Dict) -> Dict:
        """计算财务健康度指标"""
        metrics = {}
        
        # 流动比率
        current_ratio = overview.get('CurrentRatio', 'N/A')
        if current_ratio != 'N/A' and current_ratio != 'None':
            try:
                metrics['current_ratio'] = float(current_ratio)
                if metrics['current_ratio'] > 2:
                    metrics['liquidity_status'] = '优秀'
                elif metrics['current_ratio'] > 1:
                    metrics['liquidity_status'] = '良好'
                else:
                    metrics['liquidity_status'] = '警告'
            except:
                metrics['current_ratio'] = 'N/A'
                metrics['liquidity_status'] = 'N/A'
        else:
            metrics['current_ratio'] = 'N/A'
            metrics['liquidity_status'] = 'N/A'
        
        # 速动比率
        quick_ratio = overview.get('QuickRatio', 'N/A')
        if quick_ratio != 'N/A' and quick_ratio != 'None':
            try:
                metrics['quick_ratio'] = float(quick_ratio)
            except:
                metrics['quick_ratio'] = 'N/A'
        else:
            metrics['quick_ratio'] = 'N/A'
        
        # 债务权益比
        debt_to_equity = overview.get('DebtToEquity', 'N/A')
        if debt_to_equity != 'N/A' and debt_to_equity != 'None':
            try:
                metrics['debt_to_equity'] = float(debt_to_equity)
                if metrics['debt_to_equity'] < 0.5:
                    metrics['debt_status'] = '低负债'
                elif metrics['debt_to_equity'] < 1:
                    metrics['debt_status'] = '适度负债'
                else:
                    metrics['debt_status'] = '高负债'
            except:
                metrics['debt_to_equity'] = 'N/A'
                metrics['debt_status'] = 'N/A'
        else:
            metrics['debt_to_equity'] = 'N/A'
            metrics['debt_status'] = 'N/A'
        
        return metrics

    def _calculate_growth_metrics(self, overview: Dict, earnings: List[Dict]) -> Dict:
        """计算成长性指标"""
        metrics = {}
        
        # 季度营收增长率
        revenue_growth = overview.get('QuarterlyRevenueGrowthYOY', 'N/A')
        if revenue_growth != 'N/A' and revenue_growth != 'None':
            try:
                metrics['revenue_growth_yoy'] = float(revenue_growth) * 100
                metrics['revenue_growth_str'] = f"{metrics['revenue_growth_yoy']:.2f}%"
                if metrics['revenue_growth_yoy'] > 20:
                    metrics['growth_status'] = '高速增长'
                elif metrics['revenue_growth_yoy'] > 10:
                    metrics['growth_status'] = '稳健增长'
                elif metrics['revenue_growth_yoy'] > 0:
                    metrics['growth_status'] = '缓慢增长'
                else:
                    metrics['growth_status'] = '负增长'
            except:
                metrics['revenue_growth_yoy'] = 'N/A'
                metrics['revenue_growth_str'] = 'N/A'
                metrics['growth_status'] = 'N/A'
        else:
            metrics['revenue_growth_yoy'] = 'N/A'
            metrics['revenue_growth_str'] = 'N/A'
            metrics['growth_status'] = 'N/A'
        
        # 季度盈利增长率
        earnings_growth = overview.get('QuarterlyEarningsGrowthYOY', 'N/A')
        if earnings_growth != 'N/A' and earnings_growth != 'None':
            try:
                metrics['earnings_growth_yoy'] = float(earnings_growth) * 100
                metrics['earnings_growth_str'] = f"{metrics['earnings_growth_yoy']:.2f}%"
            except:
                metrics['earnings_growth_yoy'] = 'N/A'
                metrics['earnings_growth_str'] = 'N/A'
        else:
            metrics['earnings_growth_yoy'] = 'N/A'
            metrics['earnings_growth_str'] = 'N/A'
        
        # 从财报数据计算EPS增长趋势
        if earnings and len(earnings) >= 4:
            try:
                recent_eps = [float(e.get('reportedEPS', 0)) for e in earnings[:4] if e.get('reportedEPS')]
                if len(recent_eps) >= 2:
                    eps_trend = 'N/A'
                    if recent_eps[0] > recent_eps[-1]:
                        eps_trend = '上升'
                    elif recent_eps[0] < recent_eps[-1]:
                        eps_trend = '下降'
                    else:
                        eps_trend = '平稳'
                    metrics['eps_trend'] = eps_trend
                else:
                    metrics['eps_trend'] = 'N/A'
            except:
                metrics['eps_trend'] = 'N/A'
        else:
            metrics['eps_trend'] = 'N/A'
        
        return metrics

    def _calculate_efficiency_metrics(self, overview: Dict) -> Dict:
        """计算效率指标"""
        metrics = {}
        
        # 资产周转率
        asset_turnover = overview.get('AssetTurnoverTTM', 'N/A')
        if asset_turnover != 'N/A' and asset_turnover != 'None':
            try:
                metrics['asset_turnover'] = float(asset_turnover)
            except:
                metrics['asset_turnover'] = 'N/A'
        else:
            metrics['asset_turnover'] = 'N/A'
        
        # 存货周转率
        inventory_turnover = overview.get('InventoryTurnoverTTM', 'N/A')
        if inventory_turnover != 'N/A' and inventory_turnover != 'None':
            try:
                metrics['inventory_turnover'] = float(inventory_turnover)
            except:
                metrics['inventory_turnover'] = 'N/A'
        else:
            metrics['inventory_turnover'] = 'N/A'
        
        return metrics

    def _calculate_dividend_metrics(self, overview: Dict, price_data: Dict) -> Dict:
        """计算股息指标"""
        metrics = {}
        
        # 股息收益率
        dividend_yield = overview.get('DividendYield', 'N/A')
        if dividend_yield != 'N/A' and dividend_yield != 'None' and dividend_yield != '0':
            try:
                metrics['dividend_yield'] = float(dividend_yield) * 100
                metrics['dividend_yield_str'] = f"{metrics['dividend_yield']:.2f}%"
                if metrics['dividend_yield'] > 4:
                    metrics['dividend_status'] = '高股息'
                elif metrics['dividend_yield'] > 2:
                    metrics['dividend_status'] = '中等股息'
                else:
                    metrics['dividend_status'] = '低股息'
            except:
                metrics['dividend_yield'] = 0
                metrics['dividend_yield_str'] = '无股息'
                metrics['dividend_status'] = '无股息'
        else:
            metrics['dividend_yield'] = 0
            metrics['dividend_yield_str'] = '无股息'
            metrics['dividend_status'] = '无股息'
        
        # 每股股息
        dividend_per_share = overview.get('DividendPerShare', 'N/A')
        if dividend_per_share != 'N/A' and dividend_per_share != 'None':
            try:
                metrics['dividend_per_share'] = float(dividend_per_share)
                metrics['dividend_per_share_str'] = f"${metrics['dividend_per_share']:.2f}"
            except:
                metrics['dividend_per_share'] = 'N/A'
                metrics['dividend_per_share_str'] = 'N/A'
        else:
            metrics['dividend_per_share'] = 'N/A'
            metrics['dividend_per_share_str'] = 'N/A'
        
        # 派息率
        payout_ratio = overview.get('PayoutRatio', 'N/A')
        if payout_ratio != 'N/A' and payout_ratio != 'None':
            try:
                metrics['payout_ratio'] = float(payout_ratio) * 100
                metrics['payout_ratio_str'] = f"{metrics['payout_ratio']:.2f}%"
            except:
                metrics['payout_ratio'] = 'N/A'
                metrics['payout_ratio_str'] = 'N/A'
        else:
            metrics['payout_ratio'] = 'N/A'
            metrics['payout_ratio_str'] = 'N/A'
        
        return metrics

    def _generate_score_and_recommendation(self, metrics: Dict) -> Tuple[float, str]:
        """生成综合评分和投资建议"""
        score = 0
        max_score = 0
        
        # 评分规则
        scoring_rules = {
            'valuation': {
                'pe_status': {'低估': 10, '合理': 7, '高估': 3},
                'pb_status': {'低估': 10, '合理': 7, '高估': 3},
                'peg_status': {'低估': 10, '合理': 7, '高估': 3},
            },
            'profitability': {
                'roe_status': {'优秀': 10, '良好': 7, '一般': 3},
            },
            'financial_health': {
                'liquidity_status': {'优秀': 10, '良好': 7, '警告': 3},
                'debt_status': {'低负债': 10, '适度负债': 7, '高负债': 3},
            },
            'growth': {
                'growth_status': {'高速增长': 10, '稳健增长': 7, '缓慢增长': 5, '负增长': 2},
                'eps_trend': {'上升': 10, '平稳': 5, '下降': 2},
            },
            'dividend': {
                'dividend_status': {'高股息': 10, '中等股息': 7, '低股息': 5, '无股息': 3},
            }
        }
        
        # 计算得分
        for category, rules in scoring_rules.items():
            if category in metrics:
                for metric, scores in rules.items():
                    if metric in metrics[category] and metrics[category][metric] in scores:
                        score += scores[metrics[category][metric]]
                        max_score += max(scores.values())
                    elif metric in metrics[category] and metrics[category][metric] != 'N/A':
                        # 对于有值但不在预定义状态的，给中间分
                        max_score += max(scores.values())
                        score += sum(scores.values()) / len(scores)
        
        # 计算百分比得分
        if max_score > 0:
            percentage_score = (score / max_score) * 100
        else:
            percentage_score = 50  # 默认分数
        
        # 生成建议
        if percentage_score >= 80:
            recommendation = "强烈推荐 - 基本面优秀，各项指标表现良好"
        elif percentage_score >= 70:
            recommendation = "推荐 - 基本面良好，值得考虑投资"
        elif percentage_score >= 60:
            recommendation = "中性 - 基本面一般，建议谨慎观察"
        elif percentage_score >= 40:
            recommendation = "谨慎 - 基本面较弱，存在一定风险"
        else:
            recommendation = "不推荐 - 基本面较差，建议规避"
        
        return round(percentage_score, 2), recommendation

    def _get_default_overview(self, symbol: str) -> Dict:
        """获取默认的公司概况数据"""
        return {
            'Symbol': symbol,
            'Name': symbol,
            'Sector': 'Unknown',
            'Industry': 'Unknown',
            'MarketCapitalization': 'N/A',
            'PERatio': 'N/A',
            'PriceToBookRatio': 'N/A',
            'DividendYield': 'N/A',
            'EPS': 'N/A',
            'ReturnOnEquityTTM': 'N/A',
            'ReturnOnAssetsTTM': 'N/A',
            'ProfitMargin': 'N/A',
            'DebtToEquity': 'N/A',
            'CurrentRatio': 'N/A'
        }
    
    def _get_error_result(self, symbol: str, error: str) -> Dict:
        """返回错误结果"""
        return {
            'symbol': symbol,
            'company_name': 'N/A',
            'sector': 'N/A',
            'industry': 'N/A',
            'current_price': 0,
            'metrics': {
                'valuation': {'error': error},
                'profitability': {'error': error},
                'financial_health': {'error': error},
                'growth': {'error': error},
                'efficiency': {'error': error},
                'dividend': {'error': error}
            },
            'score': 0,
            'recommendation': f"无法分析: {error}",
            'last_updated': datetime.now().isoformat()
        }


# 测试函数
async def test_enhanced_fundamental_analyzer():
    """测试增强版基本面分析器"""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
    
    if not api_key:
        print("错误: 未找到 ALPHA_VANTAGE_API_KEY")
        return
    
    async with EnhancedFundamentalAnalyzer(api_key) as analyzer:
        # 测试分析苹果公司
        print("=" * 60)
        print("开始分析 AAPL (Apple Inc.)...")
        print("=" * 60)
        
        result = await analyzer.analyze_stock('AAPL')
        
        # 打印结果
        print(f"\n公司名称: {result['company_name']}")
        print(f"股票代码: {result['symbol']}")
        print(f"所属行业: {result['sector']} - {result['industry']}")
        print(f"当前股价: ${result['current_price']:.2f}")
        print(f"\n综合评分: {result['score']}/100")
        print(f"投资建议: {result['recommendation']}")
        
        print("\n" + "=" * 60)
        print("详细指标分析")
        print("=" * 60)
        
        for category, data in result['metrics'].items():
            print(f"\n【{category.upper()}】")
            for key, value in data.items():
                if not key.endswith('_str') and not key.endswith('_status'):
                    status = data.get(f"{key}_status", "")
                    str_val = data.get(f"{key}_str", value)
                    if status:
                        print(f"  - {key}: {str_val} ({status})")
                    else:
                        print(f"  - {key}: {str_val}")


if __name__ == "__main__":
    asyncio.run(test_enhanced_fundamental_analyzer())
