    #!/usr/bin/env python3
"""
简单测试脚本 - 逐步测试各个组件
"""

import os
import sys
import traceback
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

print("=" * 60)
print("组件测试")
print("=" * 60)

# 步骤1：测试环境变量
print("\n步骤 1: 环境变量")
print("-" * 40)
api_key = os.getenv('OPENAI_API_KEY')
base_url = os.getenv('OPENAI_BASE_URL')

if api_key:
    print(f"✓ OPENAI_API_KEY: {api_key[:8]}...")
else:
    print("✗ OPENAI_API_KEY 未设置")
    sys.exit(1)

if base_url:
    print(f"✓ OPENAI_BASE_URL: {base_url}")
else:
    print("ℹ OPENAI_BASE_URL: 使用默认值")

# 步骤2：测试 ChatOpenAI 导入和初始化
print("\n步骤 2: ChatOpenAI 初始化")
print("-" * 40)

try:
    from langchain_openai import ChatOpenAI
    print("✓ 导入 ChatOpenAI 成功")
    
    # 尝试创建 ChatOpenAI 实例
    llm_params = {
        "model": "gpt-3.5-turbo",
        "temperature": 0.7,
        "openai_api_key": api_key
    }
    
    if base_url:
        llm_params["openai_api_base"] = base_url
        print(f"  使用自定义 API: {base_url}")
    
    llm = ChatOpenAI(**llm_params)
    print("✓ ChatOpenAI 实例创建成功")
    
    # 测试简单调用
    print("\n步骤 3: 测试 API 调用")
    print("-" * 40)
    try:
        # 使用 invoke 方法（新版本）
        response = llm.invoke("Say 'test successful' in 3 words")
        print(f"✓ API 调用成功: {response.content if hasattr(response, 'content') else response}")
    except Exception as e:
        print(f"✗ API 调用失败: {str(e)}")
        print("  可能原因：")
        print("  1. API key 无效")
        print("  2. 网络连接问题")
        print("  3. API 服务不可用")
        
except ImportError as e:
    print(f"✗ 导入失败: {e}")
    print("  请运行: pip install langchain-openai")
    sys.exit(1)
except Exception as e:
    print(f"✗ 初始化失败: {str(e)}")
    traceback.print_exc()
    sys.exit(1)

# 步骤4：测试其他必要组件
print("\n步骤 4: 测试其他组件")
print("-" * 40)

# 测试 Memory
try:
    from langchain.memory import ConversationBufferWindowMemory
    memory = ConversationBufferWindowMemory(k=5)
    print("✓ Memory 组件正常")
except Exception as e:
    print(f"✗ Memory 组件失败: {str(e)}")

# 测试 Tools
try:
    from langchain_core.tools import Tool, StructuredTool
    print("✓ Tools 组件正常")
except:
    try:
        from langchain.tools import Tool, StructuredTool
        print("✓ Tools 组件正常 (旧版本路径)")
    except Exception as e:
        print(f"✗ Tools 组件失败: {str(e)}")

# 步骤5：测试完整的 Agent
print("\n步骤 5: 测试 StockAnalysisAgent")
print("-" * 40)

try:
    # 添加项目路径
    import sys
    from pathlib import Path
    project_dir = Path(__file__).parent
    sys.path.insert(0, str(project_dir))
    
    from tools.agent_builder import StockAnalysisAgent
    
    print("正在初始化 Agent...")
    agent = StockAnalysisAgent()
    print("✓ Agent 初始化成功！")
    
    # 检查 Agent 组件
    if hasattr(agent, 'llm') and agent.llm:
        print("  ✓ LLM 已就绪")
    if hasattr(agent, 'memory') and agent.memory:
        print("  ✓ Memory 已就绪")
    if hasattr(agent, 'tools') and agent.tools:
        print(f"  ✓ Tools 已就绪 ({len(agent.tools)} 个工具)")
    if hasattr(agent, 'agent') and agent.agent:
        print("  ✓ Agent Executor 已就绪")
        
except Exception as e:
    print(f"✗ Agent 初始化失败: {str(e)}")
    print("\n详细错误:")
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
