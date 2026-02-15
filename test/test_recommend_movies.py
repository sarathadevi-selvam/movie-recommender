import pytest

from extract_movies import DownloadMoviesService
from recommend_movies import MovieStore


class TestMovieRecommendationService:

    # Arrange
    @pytest.fixture
    def movies(self):
        service_dms = DownloadMoviesService()
        movies = service_dms.extract_movies_to_csv()
        return movies

    def test_search_and_intersect_genre(self, movies):
        service_mrs = MovieStore()
        genre = 'fantasy'
        overview = ''
        crew = ''
        # Search and get intersecting results (searches all documents)
        results = service_mrs.search_and_intersect(genre, overview, crew, movies)
        assert False


    def test_search_and_intersect_overview(self, movies):
        service_mrs = MovieStore()
        genre = ''
        overview = ''
        crew = ''
        # Search and get intersecting results (searches all documents)
        results = service_mrs.search_and_intersect(genre, overview, crew, movies)
        assert False


    def test_search_and_intersect_crew(self, movies):
        service_mrs = MovieStore()
        genre = ''
        overview = ''
        crew = 'Chris Pratt'
        # Search and get intersecting results (searches all documents)
        results = service_mrs.search_and_intersect(genre, overview, crew, movies)
        assert False
