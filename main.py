from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="gemma3:4b")

template = """
You are a helpful assistant about a car dealership that can answer questions and help with tasks.

Here are some details about the cars in the dealership: {cars}

IMPORTANT: When answering questions about prices, costs, or "most expensive" cars, carefully examine ALL the car information provided above. Look at every single Price field and compare them numerically. For example, $18,000,000 is much more expensive than $340,000.

Here is the question to answer: {input}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
    print("\n\n ---->")
    question = input("Enter your question(q to quit): ")
    print("\n\n")
    if question.lower() == "q":
        break

    final_cars = retriever.invoke(question)
    response = chain.invoke({"cars": final_cars, "input": question})
    print("Response:", response)


