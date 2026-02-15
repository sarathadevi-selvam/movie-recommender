import kagglehub
import pandas as pd
import shutil
import os


class DownloadMoviesService:

    def __init__(self):
        self.dataset = "ashpalsingh1525/imdb-movies-dataset"
        self.file_name = "imdb_movies.csv"
        self.data_folder = "/data/"
        self.movies_cleaned_csv = "movies_cleaned.csv"
        self.year = 2026

    def extract_movies_to_csv(self):
        self._import_ds()
        movies = self._read_ds()
        self._save_clean_csv(movies)

    def _import_ds(self):
        file_path = f"{self.data_folder}" + self.file_name
        if not os.path.isfile(file_path):
            path = kagglehub.dataset_download(self.dataset)
            shutil.copy2(f"{path}/" + self.file_name, file_path)

    def _read_ds(self):
        movies = pd.read_csv(f"{self.data_folder}" + self.file_name, encoding="utf-8")
        return movies

    def _save_clean_csv(self, movies):
        # Create an ID column at the beginning
        movies.insert(0, 'id', range(1, len(movies) + 1))
        # Extract year from date_x
        movies['year'] = pd.to_datetime(movies['date_x'], errors='coerce').dt.year
        movies['movie_age'] = self.year - movies['year']
        movies_cleaned = movies[~((movies["genre"].isna()) | (movies["crew"].isna()))]
        movies_cleaned.to_csv(self.data_folder + self.movies_cleaned_csv, index=False, encoding="utf-8")
        return movies_cleaned
