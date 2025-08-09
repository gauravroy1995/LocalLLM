from vector import retriever

# Test what the retriever returns for "costliest car" query
print("Testing retriever for 'costliest car' query...")
print("="*50)

query = "costliest car"
results = retriever.invoke(query)

print(f"Query: {query}")
print(f"Number of results: {len(results)}")
print()

for i, doc in enumerate(results, 1):
    print(f"Result {i}:")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print("-" * 30)