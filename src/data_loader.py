from sklearn.datasets import fetch_20newsgroups
"""
DATA CLEANING JUSTIFICATION:
The 20 Newsgroups dataset is highly noisy. I explicitly chose to remove 'headers', 'footers', 
and 'quotes' using the sklearn fetcher to prevent 'metadata leakage'. If headers are kept, 
the embedding model might cluster documents based on email addresses or routing paths rather 
than the actual semantic meaning of the text. 
I also filter out documents with fewer than 10 words, as extremely short texts lack the 
context density required to produce meaningful, distinct 384-dimensional embeddings.
"""
def load_and_clean_data(max_docs=3000):
    print("Downloading and cleaning dataset (removing headers, footers, quotes)...")
    
    dataset = fetch_20newsgroups(
        subset='all',
        remove=('headers', 'footers', 'quotes'),
        shuffle=True,
        random_state=42
    )
    
    # Filter out empty documents or ones that are too short to have semantic meaning
    cleaned_docs = [doc for doc in dataset.data if len(doc.split()) > 10]
    
    # Clean up excessive whitespace for a better API response formatting
    cleaned_docs = [" ".join(doc.split()) for doc in cleaned_docs]
    
    print(f"Loaded {len(cleaned_docs[:max_docs])} clean documents.")
    return cleaned_docs[:max_docs]