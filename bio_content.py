"""Content of the Bio page, kept free of Streamlit so the page and the technical reference
(docs/reference/build_reference.py) read the same facts."""

NAME = "Madeline Berns"
DEGREES = [
    ("M.S. Data Science", "Rutgers University (GPA 3.97)"),
    ("B.S. Neuroscience", "minor in Computing and Intelligence, Georgia Tech"),
]
SUMMARY = (
    "Data scientist with experience across clinical data management, "
    "forecasting and applied LLMs. Most recently a Clinical Data Management "
    "intern at Capricor Therapeutics, building Python reconciliation "
    "pipelines and Streamlit dashboards for a Phase II/III trial. "
    "Previously built ARIMA/XGBoost demand forecasts as a data analyst "
    "and ML pipelines for neural recordings as a research assistant."
)
LINKS = {
    "LinkedIn": "https://www.linkedin.com/in/mpberns/",
    "GitHub": "https://github.com/mberns-ru",
    "Portfolio": "https://mberns-ru.github.io",
}

PROJECTS = [
    {
        "name": "Watchwise AI",
        "icon": ":material/movie:",
        "url": "https://github.com/mberns-ru/Watchwise",
        "app": "https://watchwiseai.streamlit.app",
        "summary": (
            "LLM-powered movie recommender built on the Gemini and TMDB APIs. "
            "Turns Letterboxd ratings, reviews and lists into structured prompt "
            "context, with agentic multi-turn refinement and a self-correction "
            "loop that prevents duplicate suggestions."
        ),
    },
    {
        "name": "Dose-response curve simulator",
        "icon": ":material/science:",
        "url": "https://github.com/mberns-ru/BMS-Dose-Reponse",
        "app": None,
        "summary": (
            "1st place, Bristol Myers Squibb Challenge at Rutgers (team lead). "
            "Lets scientists simulate and fit 2-, 4- and 5-parameter logistic and "
            "linear models, compare fits, and get suggested dilution schemes."
        ),
    },
    {
        "name": "Square register analysis",
        "icon": ":material/point_of_sale:",
        "url": "https://github.com/mberns-ru/square-register-analysis",
        "app": "https://squareanalysis.streamlit.app/",
        "summary": (
            "Sales analytics platform for a local café on Supabase (PostgreSQL) "
            "with role-based access, item margins, seasonality, and 14-90 day "
            "forecasts with Monte Carlo demand uncertainty and a Claude-powered "
            "analyst."
        ),
    },
]

TECH_STACK = {
    "Languages": ["Python", "SQL", "R", "SAS"],
    "Data and ML": ["Pandas", "NumPy", "SciPy", "scikit-learn", "XGBoost", "PyTorch", "TensorFlow"],
    "Modeling": ["Monte Carlo simulation", "ARIMA", "Regression", "MMRM", "SVM", "PCA"],
    "AI and LLMs": ["Claude", "Gemini", "Agentic workflows", "NLP"],
    "Apps and BI": ["Streamlit", "Plotly", "Power BI", "Supabase", "AWS EC2"],
}

AWARDS = [
    {
        "image": "bms_challenge.jpg",
        "alt": "Madeline with the Bristol Myers Squibb Challenge group in an office hallway",
        "title": "1st place, Bristol Myers Squibb Challenge at Rutgers",
        "caption": "December 2025. Team lead on the dose-response curve dashboard.",
    },
    {
        "image": "hackgt.jpg",
        "alt": "Madeline and her team behind a neon HackGT sign at their arcade-themed booth",
        "title": "2nd place overall, HackGT 9",
        "caption": (
            "October 2022. Out of 900+ participants and 191 projects. Built CODA, a "
            "computer-vision rhythm game that teaches American Sign Language by tracking "
            "hand movements, in 36 hours with Python and Unity."
        ),
    },
]

HOBBIES = [
    ("hobby_cat_rescue.jpg", "Volunteering at a cat rescue", "Two kittens, one black and white and one black, in a rescue enclosure"),
    ("hobby_toads.jpg", "Catching and releasing toads", "A toad perched on the back of a hand"),
    ("hobby_movies.jpg", "Watching movies", "Madeline holding a poster outside the New York Film Festival"),
]
