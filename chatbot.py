from flask import Flask, request, jsonify
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph
import os
from typing import TypedDict, List
from datetime import datetime, timedelta

# ---------------- API KEYS ----------------
groq_api_key = "your_groq_api_key_here"  # Replace with your actual Groq API key
langsmith_api_key = "your_langsmith_api_key_here"  # Replace with your actual LangSmith API key

# LangSmith config
os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Chatbot_Langgraph"

# ---------------- LLM ----------------
llm = ChatGroq(api_key=groq_api_key, model="llama-3.1-8b-instant")

# ---------------- LangGraph ----------------
class ChatState(TypedDict):
    messages: List[BaseMessage]

def chatbot_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": messages + [response]}

graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.set_entry_point("chatbot")
graph.set_finish_point("chatbot")

graph_builder = graph.compile()

# ---------------- Flask ----------------
app = Flask(__name__)
conversations = {}  # In-memory storage

# ---------------- Utilities ----------------
def prune_old_messages(conversation_id, days=15):
    if conversation_id not in conversations:
        return
    now = datetime.utcnow()
    cutoff = now - timedelta(days=days)
    filtered = []
    for msg in conversations[conversation_id]:
        ts = msg.get("timestamp", now)  # default to now if missing
        if ts >= cutoff:
            filtered.append(msg)
    conversations[conversation_id] = filtered

# ---------------- Chatbot Function ----------------
def get_bot_response(user_message, conversation_id):
    prune_old_messages(conversation_id)
    history = conversations.get(conversation_id, [])
    lc_messages = []
    for msg in history:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))
    lc_messages.append(HumanMessage(content=user_message))
    try:
        output_state = graph_builder.invoke({"messages": lc_messages})
        return output_state["messages"][-1].content
    except Exception as e:
        print("Chatbot error:", e)
        return "Sorry, I'm having trouble right now."

# ---------------- Routes ----------------
@app.route("/")
def home():
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Chatbot Interface</title>
    <style>
        :root {
            --primary: #4f46e5;
            --primary-dark: #4338ca;
            --secondary: #06b6d4;
            --background: #0f172a;
            --surface: #1e293b;
            --surface-light: #334155;
            --text: #f1f5f9;
            --text-muted: #94a3b8;
            --border: #334155;
            --success: #10b981;
            --error: #ef4444;
            --user-msg: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --bot-msg: #1e293b;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--background);
            color: var(--text);
            height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
        }

        .chat-container {
            width: 95%;
            max-width: 1000px;
            height: 90vh;
            max-height: 800px;
            background: var(--surface);
            border-radius: 20px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            border: 1px solid var(--border);
        }

        .chat-header {
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            padding: 24px 28px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
        }

        .header-left {
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .bot-avatar {
            width: 48px;
            height: 48px;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
            backdrop-filter: blur(10px);
        }

        .header-info h1 {
            font-size: 20px;
            font-weight: 700;
            margin-bottom: 4px;
        }

        .status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            opacity: 0.9;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            background: var(--success);
            border-radius: 50%;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .header-actions {
            display: flex;
            gap: 12px;
        }

        .icon-button {
            width: 40px;
            height: 40px;
            background: rgba(255, 255, 255, 0.15);
            border: none;
            border-radius: 10px;
            color: white;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.3s;
            backdrop-filter: blur(10px);
        }

        .icon-button:hover {
            background: rgba(255, 255, 255, 0.25);
            transform: translateY(-2px);
        }

        .chat-messages {
            flex: 1;
            padding: 28px;
            overflow-y: auto;
            background: var(--background);
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        .chat-messages::-webkit-scrollbar {
            width: 8px;
        }

        .chat-messages::-webkit-scrollbar-track {
            background: var(--surface);
        }

        .chat-messages::-webkit-scrollbar-thumb {
            background: var(--border);
            border-radius: 4px;
        }

        .chat-messages::-webkit-scrollbar-thumb:hover {
            background: var(--surface-light);
        }

        .message {
            display: flex;
            gap: 12px;
            animation: slideIn 0.4s ease-out;
            max-width: 85%;
        }

        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .message.user {
            align-self: flex-end;
            flex-direction: row-reverse;
        }

        .message-avatar {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            flex-shrink: 0;
        }

        .message.user .message-avatar {
            background: var(--user-msg);
        }

        .message.bot .message-avatar {
            background: var(--surface-light);
            border: 1px solid var(--border);
        }

        .message-content {
            background: var(--bot-msg);
            padding: 14px 18px;
            border-radius: 16px;
            border: 1px solid var(--border);
            line-height: 1.6;
            word-wrap: break-word;
        }

        .message.user .message-content {
            background: var(--user-msg);
            border: none;
            color: white;
        }

        .message-time {
            font-size: 11px;
            color: var(--text-muted);
            margin-top: 6px;
            opacity: 0.7;
        }

        .typing-indicator {
            display: none;
            align-items: center;
            gap: 12px;
            padding: 14px 18px;
            background: var(--bot-msg);
            border-radius: 16px;
            border: 1px solid var(--border);
            max-width: 80px;
        }

        .typing-indicator.show {
            display: flex;
        }

        .typing-dots {
            display: flex;
            gap: 4px;
        }

        .typing-dots span {
            width: 8px;
            height: 8px;
            background: var(--text-muted);
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out;
        }

        .typing-dots span:nth-child(1) { animation-delay: -0.32s; }
        .typing-dots span:nth-child(2) { animation-delay: -0.16s; }

        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0.8); opacity: 0.5; }
            40% { transform: scale(1.2); opacity: 1; }
        }

        .chat-input-container {
            padding: 24px 28px;
            background: var(--surface);
            border-top: 1px solid var(--border);
        }

        .input-wrapper {
            display: flex;
            gap: 12px;
            background: var(--background);
            padding: 8px;
            border-radius: 16px;
            border: 2px solid var(--border);
            transition: border-color 0.3s;
        }

        .input-wrapper:focus-within {
            border-color: var(--primary);
        }

        .chat-input {
            flex: 1;
            background: transparent;
            border: none;
            padding: 12px 16px;
            font-size: 15px;
            color: var(--text);
            outline: none;
            font-family: inherit;
        }

        .chat-input::placeholder {
            color: var(--text-muted);
        }

        .send-button {
            padding: 12px 24px;
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .send-button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 8px 16px rgba(79, 70, 229, 0.3);
        }

        .send-button:active:not(:disabled) {
            transform: translateY(0);
        }

        .send-button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .welcome-message {
            text-align: center;
            padding: 48px 24px;
            color: var(--text-muted);
        }

        .welcome-message h2 {
            font-size: 28px;
            color: var(--text);
            margin-bottom: 12px;
        }

        .welcome-message p {
            font-size: 16px;
            line-height: 1.6;
        }

        @media (max-width: 768px) {
            .chat-container {
                width: 100%;
                height: 100vh;
                max-height: 100vh;
                border-radius: 0;
            }

            .chat-header {
                padding: 20px;
            }

            .header-info h1 {
                font-size: 18px;
            }

            .message {
                max-width: 90%;
            }
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="chat-header">
            <div class="header-left">
                <div class="bot-avatar">🤖</div>
                <div class="header-info">
                    <h1>AI Assistant</h1>
                    <div class="status">
                        <span class="status-dot"></span>
                        <span>Online</span>
                    </div>
                </div>
            </div>
            <div class="header-actions">
                <button class="icon-button" onclick="clearChat()" title="Clear chat">
                    🗑️
                </button>
            </div>
        </div>

        <div class="chat-messages" id="chatMessages">
            <div class="welcome-message">
                <h2>👋 Welcome!</h2>
                <p>I'm your AI assistant. How can I help you today?</p>
            </div>
        </div>

        <div class="chat-input-container">
            <div class="input-wrapper">
                <input 
                    type="text" 
                    id="messageInput" 
                    class="chat-input" 
                    placeholder="Type your message..."
                    onkeypress="handleKeyPress(event)"
                    autocomplete="off"
                >
                <button class="send-button" onclick="sendMessage()" id="sendButton">
                    <span>Send</span>
                    <span>→</span>
                </button>
            </div>
        </div>
    </div>

    <script>
        const conversationId = 'user_' + Math.random().toString(36).substr(2, 9);
        let isFirstMessage = true;

        function formatTime() {
            const now = new Date();
            return now.toLocaleTimeString('en-US', { 
                hour: '2-digit', 
                minute: '2-digit' 
            });
        }

        function addMessage(content, isUser) {
            const messagesDiv = document.getElementById('chatMessages');
            
            // Remove welcome message on first user message
            if (isUser && isFirstMessage) {
                const welcome = messagesDiv.querySelector('.welcome-message');
                if (welcome) welcome.remove();
                isFirstMessage = false;
            }

            const messageDiv = document.createElement('div');
            messageDiv.className = 'message ' + (isUser ? 'user' : 'bot');
            
            const avatar = document.createElement('div');
            avatar.className = 'message-avatar';
            avatar.textContent = isUser ? '👤' : '🤖';
            
            const contentWrapper = document.createElement('div');
            
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            contentDiv.textContent = content;
            
            const timeDiv = document.createElement('div');
            timeDiv.className = 'message-time';
            timeDiv.textContent = formatTime();
            
            contentWrapper.appendChild(contentDiv);
            contentWrapper.appendChild(timeDiv);
            
            messageDiv.appendChild(avatar);
            messageDiv.appendChild(contentWrapper);
            messagesDiv.appendChild(messageDiv);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function showTypingIndicator() {
            const messagesDiv = document.getElementById('chatMessages');
            const messageDiv = document.createElement('div');
            messageDiv.className = 'message bot';
            messageDiv.id = 'typingIndicator';
            
            const avatar = document.createElement('div');
            avatar.className = 'message-avatar';
            avatar.textContent = '🤖';
            
            const indicator = document.createElement('div');
            indicator.className = 'typing-indicator show';
            indicator.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';
            
            messageDiv.appendChild(avatar);
            messageDiv.appendChild(indicator);
            messagesDiv.appendChild(messageDiv);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function hideTypingIndicator() {
            const typingDiv = document.getElementById('typingIndicator');
            if (typingDiv) typingDiv.remove();
        }

        async function sendMessage() {
            const input = document.getElementById('messageInput');
            const sendButton = document.getElementById('sendButton');
            const message = input.value.trim();
            
            if (!message) return;
            
            addMessage(message, true);
            input.value = '';
            sendButton.disabled = true;
            showTypingIndicator();
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        message: message,
                        conversation_id: conversationId
                    })
                });
                
                const data = await response.json();
                hideTypingIndicator();
                
                if (response.ok) {
                    addMessage(data.response, false);
                } else {
                    addMessage('Sorry, there was an error processing your message.', false);
                }
            } catch (error) {
                hideTypingIndicator();
                addMessage('Sorry, there was an error connecting to the server.', false);
                console.error('Error:', error);
            } finally {
                sendButton.disabled = false;
                input.focus();
            }
        }

        function handleKeyPress(event) {
            if (event.key === 'Enter') {
                sendMessage();
            }
        }

        async function clearChat() {
            if (confirm('Are you sure you want to clear the chat history?')) {
                try {
                    await fetch('/clear/' + conversationId, {
                        method: 'POST'
                    });
                    
                    const messagesDiv = document.getElementById('chatMessages');
                    messagesDiv.innerHTML = '<div class="welcome-message"><h2>👋 Welcome!</h2><p>I\\'m your AI assistant. How can I help you today?</p></div>';
                    isFirstMessage = true;
                } catch (error) {
                    alert('Error clearing chat history');
                    console.error('Error:', error);
                }
            }
        }

        // Focus input on load
        document.getElementById('messageInput').focus();
    </script>
</body>
</html>
"""
    return html_content

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message")
    conversation_id = data.get("conversation_id", "default")
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    conversations.setdefault(conversation_id, [])
    prune_old_messages(conversation_id)
    conversations[conversation_id].append({
        "role": "user",
        "content": user_message,
        "timestamp": datetime.utcnow()
    })
    bot_response = get_bot_response(user_message, conversation_id)
    conversations[conversation_id].append({
        "role": "assistant",
        "content": bot_response,
        "timestamp": datetime.utcnow()
    })
    return jsonify({"response": bot_response, "conversation_id": conversation_id})

@app.route("/history/<conversation_id>")
def get_history(conversation_id):
    prune_old_messages(conversation_id)
    history = conversations.get(conversation_id, [])
    formatted = [
        {**msg, "timestamp": msg["timestamp"].isoformat()} for msg in history
    ]
    return jsonify({"history": formatted})

@app.route("/clear/<conversation_id>", methods=["POST"])
def clear_history(conversation_id):
    conversations.pop(conversation_id, None)
    return jsonify({"status": "cleared"})

# ---------------- Run Flask ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
