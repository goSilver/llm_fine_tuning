#2.通过fastAPI+vllm的方式启动模型服务,推荐将其在一个fastapi_server.py文件中启动
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from openai import AsyncOpenAI #异步的客户端
import json
from dotenv import load_dotenv
import os
load_dotenv()
openai_api_key = os.getenv("api_key") #加载能够访问模型的api_key .env  api_key = ""
# 设置 OpenAI API 密钥和 API 基础地址，这里指向 vLLM 的 API 服务器
openai_api_base = "http://localhost:6000/v1"  # vLLM 服务器的默认地址

# 创建 OpenAI 客户端实例，连接到本地 vLLM 服务
client = AsyncOpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)
# 定义请求模型 - 所有参数都是可选的
class GenerateRequest(BaseModel):
    prompt: str  # 只有 prompt 是必需的,一个包含历史对话和本轮对话的字符串
    # history: list
    model: Optional[str] = ""  # 默认模型名称
    is_stream: Optional[bool] = True  # 通过这个参数控制流式/非流式
    max_tokens: Optional[int] = 32768
    temperature: Optional[float] = 0.6
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 20
    system_message: Optional[str] = None
    api_key: Optional[str] = "" #新增api_key的校验

# 设置默认参数值
DEFAULT_MODEL = ""
DEFAULT_IS_STREAM = True
DEFAULT_MAX_TOKENS = 32768
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
api_key=""
async def generate_text(prompt: str, model: str = DEFAULT_MODEL, is_stream: bool = DEFAULT_IS_STREAM, 
                       max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = DEFAULT_TEMPERATURE, 
                       top_p: float = DEFAULT_TOP_P, top_k: int = DEFAULT_TOP_K, 
                       system_message: str = None,api_key: str = ""): #history
    #校验api_key是否正确，如果不正确接口调用报错

    """生成文本"""
    # 构建消息列表
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})
    
    # 生成流式回复
    if is_stream:
        try:
            stream = await client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                extra_body={"top_k": top_k,"enable_thinking": False}
            )
            
            # 创建异步生成器用于流式响应
            async def generate_stream():
                async for chunk in stream:
                    if (chunk.choices[0].delta.content is not None and 
                        'tool_call' not in chunk.choices[0].delta.content):
                        content = chunk.choices[0].delta.content.replace("<think>","").replace("</think>","").replace("\n","")
                        # 返回格式化的数据
                        data = json.dumps({"content": content}, ensure_ascii=False)
                        yield f"{data}\n\n"
                yield "[DONE]\n\n"
            
            return generate_stream()
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"流式生成失败: {str(e)}")
    
    # 生成非流式回复
    else:
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                stream=False,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                extra_body={"top_k": top_k,"enable_thinking": False}
            )
            
            # 提取回复内容
            if response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.replace("<think>","").replace("</think>","").replace("\n","").replace("</tool_call>","").replace("<tool_call>","")
            else:
                return "模型未返回有效回复"
                
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"非流式生成失败: {str(e)}")

app = FastAPI(title="vLLM API Server", description="基于vLLM的流式和非流式文本生成API")
@app.post("/generate")
async def generate(request: GenerateRequest):
    """统一的生成接口，通过 is_stream 参数控制流式/非流式"""
    if request.api_key!="sk-123456":
        return {"content":"请输入正确的api_key进行访问"}
    try:
        # 使用请求中的参数，如果没有则使用默认值
        result = await generate_text(
            prompt=request.prompt,
            model=request.model or DEFAULT_MODEL,
            is_stream=request.is_stream if request.is_stream is not None else DEFAULT_IS_STREAM,
            max_tokens=request.max_tokens or DEFAULT_MAX_TOKENS,
            temperature=request.temperature or DEFAULT_TEMPERATURE,
            top_p=request.top_p or DEFAULT_TOP_P,
            top_k=request.top_k or DEFAULT_TOP_K,
            system_message=request.system_message,
            api_key=request.api_key #传递api_key
        )
        # 根据是否是流式返回不同的响应
        if request.is_stream:
            return StreamingResponse( #http sse框架，轻量级的流式传输框架
                result,
                media_type="text/event-stream; charset=utf-8",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        else:
            return {"content": result}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
