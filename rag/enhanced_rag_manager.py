# rag/enhanced_rag_manager.py
"""
增强的RAG管理器 - 集成RAG-Anything框架
为股票分析系统提供多模态文档处理和智能查询能力
"""

import os
import json
import asyncio
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from pathlib import Path
import base64
import pandas as pd
import numpy as np
from PIL import Image
import io
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 尝试导入RAG-Anything组件
try:
    from raganything import RAGAnything, RAGAnythingConfig
except ImportError:
    try:
        # 尝试其他可能的包名
        from rag_anything import RAGAnything, RAGAnythingConfig
    except ImportError:
        logger.warning("RAG-Anything not installed. Using fallback mode.")
        RAGAnything = None
        RAGAnythingConfig = None

# 导入LightRAG组件
try:
    from lightrag import LightRAG
    from lightrag.llm import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc
except ImportError:
    logger.warning("LightRAG not installed. Some features will be limited.")
    LightRAG = None
    openai_complete_if_cache = None
    openai_embed = None
    EmbeddingFunc = None


class EnhancedRAGManager:
    """增强的RAG管理器 - 专为股票分析优化"""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        """
        初始化增强的RAG管理器

        Args:
            api_key: OpenAI API密钥
            base_url: API基础URL（可选）
        """
        self.api_key = api_key
        self.base_url = base_url or "https://api.openai.com/v1"

        # 设置工作目录
        self.working_dir = Path("./rag_storage")
        self.output_dir = Path("./output")
        self.reports_dir = Path("./data_storage/financial_reports")
        self.charts_dir = Path("./data_storage/technical_charts")
        self.documents_dir = Path("./rag_storage/documents")
        self.indexes_dir = Path("./rag_storage/indexes")

        # 创建必要的目录
        for dir_path in [
            self.working_dir, self.output_dir, self.reports_dir,
            self.charts_dir, self.documents_dir, self.indexes_dir
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # 初始化RAG实例
        self.rag = None
        self.lightrag = None
        self._initialize_rag_system()

        # 文档跟踪
        self.processed_documents = {}
        self.knowledge_graph = {}

        logger.info("Enhanced RAG Manager initialized successfully")

    def _initialize_rag_system(self):
        """初始化RAG系统"""
        try:
            if RAGAnything and RAGAnythingConfig:
                self.rag = self._initialize_rag()
            else:
                logger.warning("RAG-Anything not available, using LightRAG fallback")
                self._initialize_lightrag()
        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {str(e)}")
            self._initialize_lightrag()

    def _initialize_rag(self) -> Optional[Any]:
        """初始化RAG-Anything实例"""
        if not RAGAnything or not RAGAnythingConfig:
            return None

        try:
            # 创建RAG配置
            config = RAGAnythingConfig(
                working_dir=str(self.working_dir),
                parser="marker",  # 使用marker作为备选解析器
                parse_method="auto",  # 自动选择解析方法
                enable_image_processing=True,  # 启用图像处理
                enable_table_processing=True,  # 启用表格处理
                enable_equation_processing=True,  # 启用公式处理
            )

            # 初始化RAG实例
            rag = RAGAnything(
                config=config,
                llm_model_func=self._create_llm_func(),
                vision_model_func=self._create_vision_func(),
                embedding_func=self._create_embedding_func(),
            )

            return rag
        except Exception as e:
            logger.error(f"Failed to initialize RAG-Anything: {str(e)}")
            return None

    def _initialize_lightrag(self):
        """初始化LightRAG作为后备方案"""
        if not LightRAG:
            logger.warning("LightRAG not available")
            self.lightrag = None
            return

        try:
            self.lightrag = LightRAG(
                working_dir=str(self.working_dir),
                llm_model_func=self._create_llm_func(),
                embedding_func=self._create_embedding_func() if EmbeddingFunc else None,
            )
            logger.info("LightRAG initialized as fallback")
        except Exception as e:
            logger.error(f"Failed to initialize LightRAG: {str(e)}")
            self.lightrag = None

    def _create_llm_func(self):
        """创建LLM函数"""
        if not openai_complete_if_cache:
            # 使用OpenAI API直接调用作为后备
            import openai
            openai.api_key = self.api_key
            openai.api_base = self.base_url

            def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                for msg in history_messages:
                    messages.append(msg)
                messages.append({"role": "user", "content": prompt})

                try:
                    response = openai.ChatCompletion.create(
                        model="gpt-4o-mini",
                        messages=messages,
                        **kwargs
                    )
                    return response.choices[0].message.content
                except Exception as e:
                    logger.error(f"LLM call failed: {str(e)}")
                    return f"Error: {str(e)}"

            return llm_func
        else:
            def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
                return openai_complete_if_cache(
                    "gpt-4o-mini",
                    prompt,
                    system_prompt=system_prompt,
                    history_messages=history_messages,
                    api_key=self.api_key,
                    base_url=self.base_url,
                    **kwargs,
                )

            return llm_func

    def _create_vision_func(self):
        """创建视觉模型函数"""

        def vision_func(prompt, system_prompt=None, history_messages=[],
                        image_data=None, messages=None, **kwargs):

            if not openai_complete_if_cache:
                # 使用OpenAI API直接调用
                import openai
                openai.api_key = self.api_key
                openai.api_base = self.base_url

                if messages:
                    try:
                        response = openai.ChatCompletion.create(
                            model="gpt-4o",
                            messages=messages,
                            **kwargs
                        )
                        return response.choices[0].message.content
                    except Exception as e:
                        logger.error(f"Vision call failed: {str(e)}")
                        return f"Error: {str(e)}"
                else:
                    return self._create_llm_func()(prompt, system_prompt, history_messages, **kwargs)

            # 处理多模态VLM增强查询
            if messages:
                return openai_complete_if_cache(
                    "gpt-4o",
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    api_key=self.api_key,
                    base_url=self.base_url,
                    **kwargs,
                )
            # 处理单图像
            elif image_data:
                return openai_complete_if_cache(
                    "gpt-4o",
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=[
                        {"role": "system", "content": system_prompt} if system_prompt else None,
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}
                                },
                            ],
                        }
                    ],
                    api_key=self.api_key,
                    base_url=self.base_url,
                    **kwargs,
                )
            else:
                return self._create_llm_func()(prompt, system_prompt, history_messages, **kwargs)

        return vision_func

    def _create_embedding_func(self):
        """创建嵌入函数"""
        if not EmbeddingFunc or not openai_embed:
            # 使用OpenAI API直接调用
            import openai
            openai.api_key = self.api_key
            openai.api_base = self.base_url

            def embed_func(texts):
                try:
                    response = openai.Embedding.create(
                        model="text-embedding-3-large",
                        input=texts
                    )
                    return [item['embedding'] for item in response['data']]
                except Exception as e:
                    logger.error(f"Embedding failed: {str(e)}")
                    return [[0.0] * 3072 for _ in texts]  # 返回默认嵌入

            return embed_func

        return EmbeddingFunc(
            embedding_dim=3072,
            max_token_size=8192,
            func=lambda texts: openai_embed(
                texts,
                model="text-embedding-3-large",
                api_key=self.api_key,
                base_url=self.base_url,
            ),
        )

    async def build_stock_knowledge_base(self, symbol: str) -> Dict:
        """
        构建股票知识库

        Args:
            symbol: 股票代码

        Returns:
            构建结果
        """
        logger.info(f"Building knowledge base for {symbol}")

        try:
            # 创建示例文档
            sample_docs = await self._create_sample_documents(symbol)

            # 处理文档
            if self.rag:
                # 使用RAG-Anything处理
                for doc in sample_docs:
                    await self.rag.insert_content_list(
                        content_list=[doc],
                        file_path=f"{symbol}_knowledge.md",
                        doc_id=f"{symbol}_kb_{datetime.now().strftime('%Y%m%d')}",
                        display_stats=True
                    )
            elif self.lightrag:
                # 使用LightRAG处理 - 修复：使用同步方法
                for doc in sample_docs:
                    if doc['type'] == 'text':
                        # LightRAG的insert方法是同步的，不是异步的
                        await asyncio.get_event_loop().run_in_executor(
                            None, self.lightrag.insert, doc['text']
                        )
            else:
                # 简单存储到文件
                kb_file = self.documents_dir / f"{symbol}_knowledge.json"
                with open(kb_file, 'w', encoding='utf-8') as f:
                    json.dump(sample_docs, f, ensure_ascii=False, indent=2)

            return {
                'success': True,
                'stats': {
                    'documents': len(sample_docs),
                    'images': sum(1 for d in sample_docs if d['type'] == 'image'),
                    'tables': sum(1 for d in sample_docs if d['type'] == 'table')
                }
            }
        except Exception as e:
            logger.error(f"Failed to build knowledge base: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

    async def _create_sample_documents(self, symbol: str) -> List[Dict]:
        """创建示例文档"""
        docs = [
            {
                'type': 'text',
                'text': f"""
                {symbol} 股票分析报告

                公司概况：
                {symbol} 是一家在美国上市的公司，主要业务涵盖科技创新领域。

                财务亮点：
                - 年度营收稳定增长
                - 利润率保持行业领先水平
                - 现金流充沛

                投资建议：
                基于当前的财务状况和市场表现，该股票具有一定的投资价值。
                建议投资者关注公司的季度财报和行业动态。
                """
            },
            {
                'type': 'table',
                'table_body': f"""
                | 指标 | 数值 |
                |------|------|
                | 市盈率 | 25.5 |
                | 市净率 | 4.2 |
                | ROE | 18% |
                | 毛利率 | 35% |
                """,
                'table_caption': [f'{symbol} 关键财务指标'],
                'table_footnote': ['数据来源: 最新财报']
            }
        ]
        return docs

    async def process_financial_report(self, symbol: str, file_path: str,
                                       report_type: str = "earnings") -> Dict:
        """
        处理财务报告

        Args:
            symbol: 股票代码
            file_path: 报告文件路径
            report_type: 报告类型

        Returns:
            处理结果
        """
        logger.info(f"Processing {report_type} report for {symbol}: {file_path}")

        # 验证文件
        if not Path(file_path).exists():
            return {
                'success': False,
                'error': f'文件不存在: {file_path}'
            }

        try:
            if self.rag:
                # 使用RAG-Anything处理
                output_dir = self.output_dir / f"{symbol}_reports"
                output_dir.mkdir(parents=True, exist_ok=True)

                result = await self.rag.process_document_complete(
                    file_path=file_path,
                    output_dir=str(output_dir),
                    parse_method="auto",
                    parser="marker",
                    display_stats=True,
                    doc_id=f"{symbol}_{report_type}_{datetime.now().strftime('%Y%m%d')}"
                )

                return {
                    'success': True,
                    'doc_id': f"{symbol}_{report_type}",
                    'stats': result.get('stats', {})
                }
            else:
                # 简单文本提取
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 存储处理后的文档
                processed_file = self.documents_dir / f"{symbol}_{report_type}.txt"
                with open(processed_file, 'w', encoding='utf-8') as f:
                    f.write(content)

                return {
                    'success': True,
                    'doc_id': f"{symbol}_{report_type}",
                    'stats': {'chars': len(content)}
                }

        except Exception as e:
            logger.error(f"Error processing report: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

    async def analyze_technical_chart(self, symbol: str, chart_path: str,
                                      analysis_type: str = "comprehensive") -> Dict:
        """
        分析技术图表

        Args:
            symbol: 股票代码
            chart_path: 图表路径
            analysis_type: 分析类型

        Returns:
            分析结果
        """
        logger.info(f"Analyzing {analysis_type} chart for {symbol}")

        try:
            # 检查文件是否存在
            if not Path(chart_path).exists():
                # 返回基于文本的分析
                analysis = f"""
                {symbol} 技术分析概览：

                1. 趋势分析：当前股价表现出一定的波动性
                2. 支撑与阻力：需要关注关键价位的突破
                3. 成交量：观察成交量与价格的配合情况
                4. 技术指标：RSI、MACD等指标提供交易信号参考
                5. 形态识别：注意是否形成经典的技术形态

                建议：结合多个技术指标和基本面进行综合判断
                """
            else:
                # 读取图像并编码
                with open(chart_path, 'rb') as f:
                    image_data = base64.b64encode(f.read()).decode()

                # 使用视觉模型分析
                prompts = {
                    'comprehensive': f"分析{symbol}的技术图表，包括趋势、支撑阻力、技术形态",
                    'trend': f"分析{symbol}的趋势方向和强度",
                    'pattern': f"识别{symbol}图表中的技术形态"
                }

                prompt = prompts.get(analysis_type, prompts['comprehensive'])

                vision_func = self._create_vision_func()
                analysis = vision_func(prompt, image_data=image_data)

            return {
                'success': True,
                'analysis': analysis,
                'type': analysis_type,
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Chart analysis error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'analysis': f"技术分析暂时不可用: {str(e)}"
            }

    async def analyze_financial_data(self, symbol: str, financial_df: pd.DataFrame,
                                     data_type: str = "financial_metrics") -> Dict:
        """
        分析财务数据

        Args:
            symbol: 股票代码
            financial_df: 财务数据DataFrame
            data_type: 数据类型

        Returns:
            分析结果
        """
        logger.info(f"Analyzing {data_type} for {symbol}")

        try:
            # 将DataFrame转换为文本描述
            data_description = f"""
            {symbol} 财务数据分析：

            数据概览：
            {financial_df.to_string()}

            请分析以下方面：
            1. 财务健康状况
            2. 盈利能力
            3. 成长潜力
            4. 主要风险
            """

            llm_func = self._create_llm_func()
            analysis = llm_func(data_description)

            return {
                'success': True,
                'analysis': analysis,
                'data_type': data_type,
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Financial analysis error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'analysis': "财务分析暂时不可用"
            }

    async def intelligent_query(self, query: str, symbol: Optional[str] = None,
                                mode: str = "hybrid", include_visuals: bool = False) -> str:
        """
        智能查询

        Args:
            query: 查询问题
            symbol: 股票代码（可选）
            mode: 查询模式
            include_visuals: 是否包含视觉分析

        Returns:
            查询结果
        """
        # 构建增强查询
        enhanced_query = query
        if symbol:
            enhanced_query = f"[股票: {symbol}] {query}"

        try:
            if self.rag:
                # 使用RAG-Anything查询
                result = await self.rag.aquery(enhanced_query, mode=mode)
            elif self.lightrag:
                # 使用LightRAG查询 - 修复：使用同步方法在executor中运行
                result = await asyncio.get_event_loop().run_in_executor(
                    None, self.lightrag.query, enhanced_query, mode
                )
            else:
                # 直接使用LLM
                llm_func = self._create_llm_func()
                result = llm_func(enhanced_query)

            return result

        except Exception as e:
            logger.error(f"Query error: {str(e)}")
            # 返回友好的错误消息
            return f"抱歉，我现在无法回答这个问题。请确保知识库已经构建。错误信息：{str(e)}"

    async def generate_investment_report(self, symbol: str) -> Dict:
        """
        生成投资报告

        Args:
            symbol: 股票代码

        Returns:
            报告内容
        """
        logger.info(f"Generating investment report for {symbol}")

        sections = {}

        try:
            # 1. 公司概况
            sections['overview'] = await self.intelligent_query(
                f"提供{symbol}的公司概况，包括主营业务、市场地位和竞争优势",
                symbol=symbol
            )

            # 2. 财务分析
            sections['financial'] = await self.intelligent_query(
                f"分析{symbol}的财务状况，包括营收、利润、现金流和关键财务比率",
                symbol=symbol
            )

            # 3. 技术分析
            sections['technical'] = await self.intelligent_query(
                f"提供{symbol}的技术分析，包括趋势、支撑阻力位和技术指标信号",
                symbol=symbol
            )

            # 4. 风险评估
            sections['risks'] = await self.intelligent_query(
                f"评估{symbol}的投资风险，包括市场风险、运营风险和财务风险",
                symbol=symbol
            )

            # 5. 投资建议
            sections['recommendation'] = await self.intelligent_query(
                f"基于综合分析，提供{symbol}的投资建议和目标价位",
                symbol=symbol
            )

            # 生成报告
            report = {
                'symbol': symbol,
                'generated_at': datetime.now().isoformat(),
                'sections': sections
            }

            # 保存报告
            report_path = self.output_dir / f"{symbol}_investment_report_{datetime.now().strftime('%Y%m%d')}.json"
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

            return {
                'success': True,
                'report': report,
                'saved_to': str(report_path)
            }

        except Exception as e:
            logger.error(f"Report generation error: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'report': {
                    'symbol': symbol,
                    'generated_at': datetime.now().isoformat(),
                    'sections': sections
                }
            }

    async def compare_stocks(self, symbols: List[str], metrics: List[str]) -> Dict:
        """
        比较多只股票

        Args:
            symbols: 股票代码列表
            metrics: 比较指标列表

        Returns:
            比较结果
        """
        comparison_query = f"""
        请比较以下股票: {', '.join(symbols)}

        比较维度:
        {chr(10).join(f"- {metric}" for metric in metrics)}

        请以表格形式展示比较结果，并提供投资建议。
        """

        result = await self.intelligent_query(comparison_query)

        return {
            'symbols': symbols,
            'metrics': metrics,
            'comparison': result,
            'timestamp': datetime.now().isoformat()
        }


class StockRAGAssistant:
    """股票RAG助手 - 高级接口"""

    def __init__(self, rag_manager: EnhancedRAGManager):
        """
        初始化股票RAG助手

        Args:
            rag_manager: RAG管理器实例
        """
        self.rag = rag_manager
        self.conversation_history = []

    async def chat(self, message: str, context: Optional[Dict] = None) -> str:
        """
        对话接口

        Args:
            message: 用户消息
            context: 上下文信息

        Returns:
            助手回复
        """
        # 添加到对话历史
        self.conversation_history.append({
            'role': 'user',
            'content': message,
            'timestamp': datetime.now().isoformat()
        })

        # 提取股票代码（如果有）
        symbol = None
        if context and 'symbol' in context:
            symbol = context['symbol']

        try:
            # 获取回复
            response = await self.rag.intelligent_query(
                message,
                symbol=symbol,
                mode="hybrid"
            )

            # 添加到对话历史
            self.conversation_history.append({
                'role': 'assistant',
                'content': response,
                'timestamp': datetime.now().isoformat()
            })

            return response

        except Exception as e:
            error_msg = f"抱歉，我遇到了一个问题：{str(e)}"
            self.conversation_history.append({
                'role': 'assistant',
                'content': error_msg,
                'timestamp': datetime.now().isoformat()
            })
            return error_msg

    async def answer_question(self, question: str, symbol: Optional[str] = None) -> str:
        """
        回答问题

        Args:
            question: 用户问题
            symbol: 股票代码（可选）

        Returns:
            答案
        """
        return await self.chat(question, context={'symbol': symbol} if symbol else None)

    async def analyze_portfolio(self, portfolio: List[Dict]) -> Dict:
        """
        分析投资组合

        Args:
            portfolio: 投资组合列表

        Returns:
            分析结果
        """
        try:
            total_value = sum(item.get('value', 0) for item in portfolio)

            analysis = {
                'total_value': total_value,
                'composition': {},
                'risk_analysis': '',
                'recommendations': []
            }

            # 计算组合占比
            for item in portfolio:
                symbol = item.get('symbol', 'UNKNOWN')
                value = item.get('value', 0)
                weight = value / total_value if total_value > 0 else 0

                analysis['composition'][symbol] = {
                    'weight': weight,
                    'value': value,
                    'shares': item.get('shares', 0)
                }

            # 风险分析
            symbols = [item.get('symbol', '') for item in portfolio if item.get('symbol')]
            if symbols:
                risk_query = f"""
                分析投资组合的风险：
                股票: {', '.join(symbols)}

                请评估：
                1. 组合分散度
                2. 行业集中度
                3. 系统性风险
                4. 优化建议
                """

                analysis['risk_analysis'] = await self.rag.intelligent_query(risk_query)

            return analysis

        except Exception as e:
            logger.error(f"Portfolio analysis error: {str(e)}")
            return {
                'error': str(e),
                'total_value': 0,
                'composition': {},
                'risk_analysis': f'分析失败: {str(e)}',
                'recommendations': []
            }

    async def generate_investment_report(self, symbol: str) -> Dict:
        """
        生成投资报告

        Args:
            symbol: 股票代码

        Returns:
            报告结果
        """
        try:
            # 使用RAG管理器生成报告
            report_data = await self.rag.generate_investment_report(symbol)

            if report_data.get('success'):
                # 格式化报告内容
                sections = report_data.get('report', {}).get('sections', {})

                formatted_report = f"""# {symbol} 投资分析报告

## 生成时间
{datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}

## 1. 公司概况
{sections.get('overview', '暂无数据')}

## 2. 财务分析
{sections.get('financial', '暂无数据')}

## 3. 技术分析
{sections.get('technical', '暂无数据')}

## 4. 风险评估
{sections.get('risks', '暂无数据')}

## 5. 投资建议
{sections.get('recommendation', '暂无数据')}

---
*本报告由AI系统生成，仅供参考，不构成投资建议。投资有风险，决策需谨慎。*
"""

                return {
                    'success': True,
                    'content': formatted_report,
                    'data': report_data.get('report', {})
                }
            else:
                return {
                    'success': False,
                    'error': report_data.get('error', '报告生成失败')
                }

        except Exception as e:
            logger.error(f"Report generation error: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }