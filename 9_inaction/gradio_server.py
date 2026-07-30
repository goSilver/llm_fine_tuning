import requests
import json
import gradio as gr
def generate_response(prompt, temperature=0, max_tokens=2000):
    """
    调用后端API生成流式响应
    """
    try:
        response = requests.post(
            "http://127.0.0.1:5000/generate", #你的fastapi服务的公网地址或者隧道工具的内网地址
            json={
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "is_stream": True,
                "api_key": "sk-123456"  # 固定API密钥
            },
            stream=True
        )
        
        full_response = ""
        for chunk in response.iter_lines():
            if chunk:
                chunk_str = chunk.decode('utf-8')
                if '[DONE]' in chunk_str:
                    break
                try:
                    data_obj = json.loads(chunk_str)
                    content = data_obj.get('content', '')
                    full_response += content
                    yield full_response  # 使用yield实现流式输出
                except json.JSONDecodeError:
                    continue
        
    except Exception as e:
        yield f"请求出错: {str(e)}"

def create_gradio_interface():
    """
    创建Gradio界面
    """
    with gr.Blocks(theme=gr.themes.Soft(), title="法保网LawGPT") as demo:
        gr.Markdown(
            """
            # 🏛️ 欢迎来到法保网LawGPT
            
            **专业的法律AI助手，为您提供法律咨询和解答**
            """
        )
        
        with gr.Row():
            with gr.Column(scale=4):
                chatbot = gr.Chatbot(
                    label="法保网LawGPT对话",
                    height=500,
                    show_copy_button=True
                )
                with gr.Row():
                    msg = gr.Textbox(
                        label="请输入您的问题",
                        placeholder="例如：劳动合同纠纷如何处理？",
                        lines=2,
                        scale=4
                    )
                    submit_btn = gr.Button("发送", variant="primary", scale=1)
                with gr.Accordion("高级设置", open=False):
                    with gr.Row():
                        temperature = gr.Slider(
                            minimum=0,
                            maximum=1,
                            value=0,
                            step=0.1,
                            label="创造性 (temperature)",
                            info="值越高回答越有创造性"
                        )
                        max_tokens = gr.Slider(
                            minimum=100,
                            maximum=4000,
                            value=2000,
                            step=100,
                            label="最大生成长度",
                            info="控制回答的最大长度"
                        )
                
                clear_btn = gr.Button("清空对话", variant="secondary")
        
        def user(user_message, history):
            return "", history + [[user_message, None]]
        
        def bot(history, temperature, max_tokens):
            user_message = history[-1][0]
            
            # 初始化一个空字符串用于累积响应
            history[-1][1] = ""
            
            # 调用生成函数并逐步更新响应
            for partial_response in generate_response(user_message, temperature, max_tokens):
                history[-1][1] = partial_response
                yield history
        
        # 绑定事件
        msg.submit(
            user,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot],
            queue=False
        ).then(
            bot,
            inputs=[chatbot, temperature, max_tokens],
            outputs=[chatbot]
        )
        
        submit_btn.click(
            user,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot],
            queue=False
        ).then(
            bot,
            inputs=[chatbot, temperature, max_tokens],
            outputs=[chatbot]
        )
        
        clear_btn.click(
            lambda: None,
            None,
            chatbot,
            queue=False
        )
        
        # 添加示例问题
        gr.Examples(
            examples=[
                "劳动合同纠纷应该怎么处理？",
                "离婚财产分割的法律规定是什么？",
                "民间借贷纠纷的诉讼时效是多久？",
                "如何申请劳动仲裁？",
                "消费者权益受到侵害如何维权？"
            ],
            inputs=msg,
            label="常见问题示例"
        )

    return demo

if __name__ == "__main__":
    # 创建并启动Gradio应用
    demo = create_gradio_interface()
    demo.launch(
        server_name="0.0.0.0",  # 允许外部访问
        server_port=6006,       # 端口号
        share=False,            # 是否生成公共链接
        inbrowser=True          # 自动在浏览器打开
    ) 
#启动服务后就能在http://localhost(your_ip):6012 打开前端页面
