import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    temperature=0.7
)


def main():

    print("Welcome to NexusAI!")
    print("Type 'exit' to quit.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("NexusAI: Goodbye!")
            break

        if not user_input:
            continue

        try:
            response = model.invoke(user_input)
            print("NexusAI:", response.content)

        except Exception as error:
            print("Error:", error)


if __name__ == "__main__":
    main()