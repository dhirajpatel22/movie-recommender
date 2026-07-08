# Movie Recommender System

A machine learning-powered movie recommendation web application built with **Python**, **Flask**, and **scikit-learn**. The system uses a **hybrid recommendation system**, combining collaborative filtering with an **SVD** model and content-based filtering using **TF-IDF similarity**. A comparison between collaborative filtering and content-based filtering is done, along with a comparison between the **KNN** and **SVD** models to justify choosing **SVD** for the web app.

## Features

- Search for a movie title with fuzzy matching support
- Receive personalized movie recommendations
- Hybrid of collaborative and content-based filtering, powered by SVD and TF-IDF similarity.
- Fast recommendations using preprocessed data structures
- Movie posters retrieved automatically using the OMDb API
- Simple and responsive Flask web interface
- Built using real-world MovieLens ratings data

## Tech Stack

| Category | Technology |
|-----------|------------|
| Backend | Flask |
| Machine Learning | scikit-learn (SVD & TF-IDF Vectorizer) |
| Data Processing | Pandas, SciPy |
| Frontend | HTML, CSS|
| API | OMDb API |
| Dataset | MovieLens |

## Project Structure

```text
movie-recommender/
├── data/                  # Movie data CSVs from Kaggle The Movies Dataset
├── requirements.txt       # Python dependencies
├── model.ipynb            # Data preprocesseing & model training
├── .env                   # OMBd API Key (not committed)
├── .gitignore
├── README.md
├── app.py                 # Flask application
├── recommend.py           # Recommendation logic
├── templates/
    ├── index.html
    ├── movie.html
    └── try-again.html
├── static/
    └── style.css
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/dhirajpatel22/movie-recommender.git
cd movie-recommender
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**macOS/Linux**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```
## OMDb API Setup

This project uses the **OMDb (The Open Movie Database) API** to retrieve movie posters.

### 1. Get a free API key

Visit:

**https://www.omdbapi.com**

- Click API Key.
- Select the Free plan.
- Enter your email address & information.
- Verify your email.
- Copy the API key that is emailed to you.

### 2. Create a `.env` file

In the project's root directory, create a file named:

```text
.env
```

Add your API key:

```env
API_KEY=your_api_key_here
```

For example:

```env
API_KEY=abc12345
```

## Running the Application

### Step 1: Generate the Model Files

Open and run model.ipynb from start to finish. The notebook trains the recommendation model and generates the required serialized files (the models and recommendation data).
These files are saved as `.pkl` files.

### Step 2: Start the Flask Server

```bash
python app.py
```

### Step 3: Open the Application

Navigate to:

```text
http://127.0.0.1:5000
```

## How It Works

1. The user enters a movie title.
2. The system finds the closest matching movie using fuzzy string matching.
3. A hydrid recommendation model identifies movies with similar user-rating patterns and content (genre, keywords, cast, & director).
4. The top recommendations are returned and displayed on the webpage.

## Performance Optimization

To improve response times, the application preprocesses the movie dataset and stores key data structures as serialized files. Instead of rebuilding the user-movie matrix and content matrix every time the application starts, the recommender loads:

- Sparse user-movie rating matrix
- Movie index mappings
- Movie lookup tables
- Sparse TF-IDF content matrix
- Trained SVD model
- Preprocessed recommendation data with cached poster URLs

This significantly reduces startup time and allows recommendations to be generated much faster.

## Dataset

This project uses The Movies Dataset from kaggle. https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset/?select=movies_metadata.csv

## Future Improvements

- Deploy the application to Render or Railway
- Add user accounts and personalized recommendations based on profiles rather than a singular movie
- Allow filtering recommendations by genre, release year, or rating
- Experiment with neural recommendation systems

## Author

**Dhiraj Patel**

- Boston University — B.S. in Data Science
- GitHub: https://github.com/dhirajpatel22

## License

This project is licensed under the MIT License.

---

If you found this project interesting, consider giving the repository a star on GitHub.