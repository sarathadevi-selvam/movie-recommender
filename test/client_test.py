from extract_movies import DownloadMoviesService
from recommend_movies import MovieStore, RAGApplication

import os, logging, time
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)
load_dotenv()

def main():
    # service_dms = DownloadMoviesService()
    # movies = service_dms.extract_movies_to_csv()
    # genre = 'fantasy'
    # overview = 'Super heroes saving the universe'
    # crew = 'robert'
    #,
    # service_mrs = MovieRecommendationService()
    # # Search and get intersecting results (searches all documents)
    # results = service_mrs.search_and_intersect(genre, overview, crew, movies,1000)
    # response=results[['id', 'names', 'genre', 'overview', 'crew']].head(10)
    #
    # service_rag = RAGApplication()
    # service_rag.run(overview)
    # return response.to_dict()
    # return Response(response.to_json(orient="records"), media_type="application/json")

    service_dms = DownloadMoviesService()
    service_dms.extract_movies_to_csv()
    # genre = 'fantasy'
    query = 'Romantic , christmas'
    # crew = 'robert'


    ollama_api_key = os.environ.get('OLLAMA_API_KEY')
    ollama_api_host = os.environ.get('OLLAMA_API_HOST')
    huggingface_api_key=os.environ.get('HUGGINGFACE_API_KEY')

    data_folder = os.environ.get('DATA_DIR')
    db_host = os.environ.get('DB_HOST')
    db_port = os.environ.get('DB_PORT')

    service_mrs = MovieStore(data_folder, db_host, db_port, huggingface_api_key)
    movies_VS = service_mrs.create_vector_store("movies")
    # Search and get intersecting results (searches all documents)

    service_rag = RAGApplication(ollama_api_key,ollama_api_host)
    response = service_rag.run(query, movies_VS)
    # return response.to_dict()
    return response


if __name__ == '__main__':
    print(main())