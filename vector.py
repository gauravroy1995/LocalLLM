from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd


# Try different encodings to handle special characters
try:
    df = pd.read_csv("cars_data.csv", encoding='utf-8')
except UnicodeDecodeError:
    try:
        df = pd.read_csv("cars_data.csv", encoding='latin-1')
    except UnicodeDecodeError:
        df = pd.read_csv("cars_data.csv", encoding='cp1252')
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    for index, row in df.iterrows():
        # Create properly formatted document with clear labels
        page_content = f"""Car: {row["Cars Names"]}
Company: {row["Company Names"]}
Engine: {row["Engines"]}
Engine Capacity: {row["CC/Battery Capacity"]}
Horsepower: {row["HorsePower"]}
Top Speed: {row["Total Speed"]}
Acceleration (0-100 km/h): {row["Performance(0 - 100 )KM/H"]}
Price: {row["Cars Prices"]}
Fuel Type: {row["Fuel Types"]}
Seats: {row["Seats"]}
Torque: {row["Torque"]}"""
        
        documents.append(Document(
            page_content=page_content, 
            metadata={
                "company": str(row["Company Names"]),
                "car_name": str(row["Cars Names"]),
                "price": str(row["Cars Prices"]),
                "top_speed": str(row["Total Speed"]),
                "horsepower": str(row["HorsePower"])
            }
        ))
        ids.append(str(index))

vector_store = Chroma(collection_name="cars", persist_directory=db_location, embedding_function=embeddings)

if add_documents:
    vector_store.add_documents(documents = documents, ids=ids)

# Create a more intelligent retriever that can handle price-based queries
def smart_retriever(query: str):
    # Check if query is about price/cost
    price_keywords = ['cost', 'price', 'expensive', 'cheap', 'afford', 'budget', 'money']
    is_price_query = any(keyword in query.lower() for keyword in price_keywords)
    
    if is_price_query:
        # For price queries, get more results to ensure we capture expensive cars
        docs = vector_store.similarity_search(query, k=10)
    else:
        # For other queries, use standard retrieval
        docs = vector_store.similarity_search(query, k=3)
    
    return docs

# Create a custom retriever that handles price-based queries better
class PriceAwareRetriever:
    def __init__(self, vector_store, df):
        self.vector_store = vector_store
        self.df = df
    
    def invoke(self, query: str):
        # Check if query is about price/cost
        price_keywords = ['cost', 'price', 'expensive', 'cheap', 'afford', 'budget', 'money', 'priciest', 'costliest']
        is_price_query = any(keyword in query.lower() for keyword in price_keywords)
        
        if is_price_query:
            # For price queries, use pandas to get top expensive cars
            # Clean price column and sort
            df_clean = self.df.copy()
            df_clean['price_num'] = df_clean['Cars Prices'].str.replace('$', '').str.replace(',', '').str.replace(' ', '').astype(int)
            
            # Get top 10 most expensive cars
            top_expensive = df_clean.nlargest(10, 'price_num')
            
            # Convert back to documents
            documents = []
            for _, row in top_expensive.iterrows():
                page_content = f"""Car: {row["Cars Names"]}
Company: {row["Company Names"]}
Engine: {row["Engines"]}
Engine Capacity: {row["CC/Battery Capacity"]}
Horsepower: {row["HorsePower"]}
Top Speed: {row["Total Speed"]}
Acceleration (0-100 km/h): {row["Performance(0 - 100 )KM/H"]}
Price: {row["Cars Prices"]}
Fuel Type: {row["Fuel Types"]}
Seats: {row["Seats"]}
Torque: {row["Torque"]}"""
                
                from langchain_core.documents import Document
                doc = Document(
                    page_content=page_content,
                    metadata={
                        "company": str(row["Company Names"]),
                        "car_name": str(row["Cars Names"]),
                        "price": str(row["Cars Prices"]),
                        "top_speed": str(row["Total Speed"]),
                        "horsepower": str(row["HorsePower"])
                    }
                )
                documents.append(doc)
            
            return documents
        else:
            # For non-price queries, use standard vector search
            return self.vector_store.similarity_search(query, k=5)

# Use our custom retriever
retriever = PriceAwareRetriever(vector_store, df)



