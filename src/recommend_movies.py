import pandas as pd
import chromadb
import logging

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from .helper import collection_exists

logger = logging.getLogger(__name__)


class MovieStore:

    def __init__(self, data_folder, db_host, db_port, huggingface_api_key):
        self.genre = "genre"
        self.overview = "overview"
        self.crew = "crew"
        self.movies_cleaned_csv = "movies_cleaned.csv"

        self.data_folder = f"{data_folder}/"
        self.chroma_folder = f"{self.data_folder}chroma_db"
        self.db_host = db_host
        self.db_port = db_port
        self.huggingface_api_key = huggingface_api_key

    def _import_files(self):
        movies = pd.read_csv(self.data_folder + self.movies_cleaned_csv)
        return movies

    def create_vector_store(self, collection):
        """
        Create a Chroma vector store from a text file.
        Parameters:
        collection (str): name of the collection to load
        Returns:
        db_movies: Chroma vector store object
        """
        # Load documents

        filename = f"{self.data_folder}movies_cleaned.csv"

        logger.info(f"Loading movie data from {filename}")
        # embeddings = OllamaEmbeddings(
        #     model="embeddinggemma",  # Must be an embedding model
        #     base_url=self.base_url
        # )
        embeddings = HuggingFaceEndpointEmbeddings(
            huggingfacehub_api_token=self.huggingface_api_key,
            model="google/embeddinggemma-300m",
        )

        #chroma_client = chromadb.PersistentClient(path=self.chroma_folder)
        chroma_client = chromadb.HttpClient(host=self.db_host, port=self.db_port, ssl=False)

        # load db if already exists
        if collection_exists(chroma_client, collection):
            logger.info("Loading Chroma vector store...")
            db_movies = Chroma(
                collection_name=collection,
                client=chroma_client,
                embedding_function=embeddings
            )
        else: # Build Chroma vector store
            # Create embeddings using Ollama Nomic model
            logger.info("Creating Chroma vector store...")
            raw_documents = TextLoader(filename, encoding="utf-8").load()
            # Setting the chunkzize=0 focuses on spliting on the seperator rather than chunk size
            text_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0, separator='\n')
            documents = text_splitter.split_documents(raw_documents)
            texts = [doc.page_content for doc in documents]  # Ollama requires list of strings

            db_movies = Chroma.from_texts(
                texts,
                embedding=embeddings,
                collection_name=collection,
                client=chroma_client
            )

        return db_movies

    def extract_ids(self, docs, movies, tagged_column, filter_words=None):
        # Extract IDs from search results
        # The document content corresponds to the tagged text, and we need to find the index
        # Since tagged data are created with one line per movie (index + 1 = id)
        ids = []
        for doc in docs:
            # Get the document content
            content = doc.page_content
            # For crew, filter to only include documents that contain ALL words from crew_input
            if filter_words:
                # Check if ALL words from filter_words are in the content (case-insensitive)
                content_lower = content.lower()
                filter_words_lower = [word.lower() for word in filter_words if word.strip()]
                if filter_words_lower and not all(word in content_lower for word in filter_words_lower):
                    continue  # Skip this document if it doesn't contain all filter words

            # Find the index in the original dataframe where this content matches
            # The tagged data are created from movies[tagged_column], so we can match
            matches = movies[movies[tagged_column] == content]
            if not matches.empty:
                ids.extend(matches['id'].tolist())
        return set(ids)


class RAGApplication:
    def __init__(self, ollama_api_key, ollama_api_host):
        self.ollama_api_key = ollama_api_key
        self.ollama_api_host = ollama_api_host
        self.rag_chain = self.create_RAG_movies()

    def run(self, question, vector_store):
        # Retrieve relevant documents
        #db_movies_genre = self.create_vector_store(self.genre)
        #db_movies_overview = self.create_vector_store(self.overview)
        #db_movies_crew = self.create_vector_store(self.crew)

        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        # Retrieve relevant documents
        documents = retriever.invoke(question)
        # Extract content from retrieved documents
        doc_texts = "\\n".join([doc.page_content for doc in documents])
        logger.info({"question": question, "documents": doc_texts})
        # Get the answer from the language model
        answer = self.rag_chain.invoke({"question": question, "documents": doc_texts})
        return answer

    def create_RAG_movies(self):

        prompt = PromptTemplate(
            template="""You are an assistant for recommending movies.
            Use the following documents, that contains id, movie name, description, year released, crew, to answer the question.
            If you don't know the answer, just say that you don't know.
            If the question is not related to movies, say that you don't know.
            
            Use three sentences maximum and keep the answer as list of 3 movies in the following format:
            Question: {question}
            Documents: {documents}
            Answer:
                {{
                    Title:
                    Overview:
                    Genre:
                    Crew:
                }}
            """,
            input_variables=["question", "documents"],
        )

        # Initialize the LLM with ministral-3:8b-cloud model
        llm = ChatOllama(
            model="ministral-3:8b-cloud",
            temperature=0.1,
            base_url=self.ollama_api_host,
            headers={
                "Authorization": f"Bearer {self.ollama_api_key}"
            }
        )

        rag_chain = prompt | llm | StrOutputParser()

        return rag_chain
