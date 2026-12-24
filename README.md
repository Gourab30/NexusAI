# NexusAI
An extensible AI assistant powered by LangChain, Generative AI, RAG and Agentic AI, featuring conversational memory, document intelligence and autonomous tool calling as planned capabilities.


## Development Progress

### Day 1 - Basic Chatbot
- Integrated LangChain and Groq LLM.
- Implemented terminal-based chatbot.
- Configured environment variables.

### LangGraph Integration and Persistence

- Graph-based chatbot architecture using LangGraph.
- Shared conversation state using TypedDict.
- Message accumulation using add_messages reducer.
- Checkpoint-based persistence using InMemorySaver.
- Conversational memory across graph invocations.
- Thread-based conversation isolation.
- State and checkpoint history inspection support.

### Current Limitations

- Conversation checkpoints are stored in RAM.
- Chat history is lost when the application restarts.
- Currently uses a single predefined thread ID.
- Database-backed persistence will be implemented later.
