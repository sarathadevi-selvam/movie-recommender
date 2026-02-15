from .extract_movies import DownloadMoviesService
from .recommend_movies import MovieStore, RAGApplication

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
import os, logging, time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI()

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    response_time = time.perf_counter() - start_time
    logger.info(f"{request.method} {request.url.path} {response.status_code} {response_time:.3f}s")
    return response

@app.middleware("http")
async def exception_handling_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        # Do some logging here
        print(str(e))
        return JSONResponse(content=f"Something went wrong : {repr(e)}", status_code=500)
@app.get("/")
async def health_check():
    return {"health_check": "OK"}

@app.get("/search")
async def search(query: str | None = None):
    service_dms = DownloadMoviesService()
    service_dms.extract_movies_to_csv()
    #genre = 'fantasy'
    #overview = 'Super heroes saving the universe'
    #crew = 'robert'

    data_folder = os.environ.get('DATA_DIR')
    db_host = os.environ.get('DB_HOST')
    db_port=os.environ.get('DB_PORT')
    ollama_api_key = os.environ.get('OLLAMA_API_KEY')
    ollama_api_host = os.environ.get('OLLAMA_API_HOST')
    huggingface_api_key = os.environ.get('HUGGINGFACE_API_KEY')

    service_mrs = MovieStore(data_folder, db_host, db_port, huggingface_api_key)
    movies_VS = service_mrs.create_vector_store("movies")
    # Search and get intersecting results (searches all documents)

    service_rag = RAGApplication(ollama_api_key, ollama_api_host)
    response = service_rag.run(query, movies_VS)
    
    #return response.to_dict()
    return Response(content=response, media_type="application/json")
