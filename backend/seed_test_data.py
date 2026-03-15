"""Seed a realistic model dataset with canonical metadata for testing H-MEM."""

import asyncio
import logging
from app.memory.database import init_db, insert_episode, get_tree_stats, get_memory_count, rebuild_internal_nodes
from app.memory.canonical import infer_metadata_from_memory
from app.core.embeddings import get_embedding

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Simulated year of conversations — diverse facts across many domains
FACTS = [
    # --- IDENTITY ---
    ("identity", "name", "full_name", "The user's name is Aarav Mehta", 1.0),
    ("identity", "age", "birth_year", "The user is 22 years old, born in 2003", 0.8),
    ("identity", "birthday", "birth_date", "The user's birthday is on March 15th", 0.8),
    ("identity", "nickname", "nickname", "The user's friends call him AM", 0.5),
    ("identity", "hometown", "origin_city", "The user is originally from Indore, Madhya Pradesh", 0.8),
    ("identity", "language", "mother_tongue", "The user's mother tongue is Hindi", 0.5),
    ("identity", "language", "spoken_languages", "The user speaks Hindi, English, and a little bit of French", 0.5),

    # --- EDUCATION ---
    ("education", "university", "current_university", "The user studies Computer Science at Northbridge University in Pune", 0.8),
    ("education", "year", "academic_year", "The user is in their 4th year of BTech", 0.8),
    ("education", "gpa", "current_gpa", "The user's current CGPA is 8.7 out of 10", 0.7),
    ("education", "course", "favorite_course", "The user's favorite course was Machine Learning taught by Prof. Sharma", 0.5),
    ("education", "course", "difficult_course", "The user found Compiler Design very difficult", 0.5),
    ("education", "project", "major_project", "The user's major project is about hierarchical memory for LLMs called LIHME", 0.8),
    ("education", "project", "minor_project", "The user built a sentiment analysis tool using BERT for their minor project in 3rd year", 0.6),
    ("education", "certification", "aws_cert", "The user completed AWS Cloud Practitioner certification in June 2025", 0.6),

    # --- WORK ---
    ("work", "internship", "summer_2025", "The user interned at Infosys as a backend developer during summer 2025", 0.8),
    ("work", "internship", "tech_stack_infosys", "The user worked with Java Spring Boot and PostgreSQL at Infosys", 0.6),
    ("work", "job_search", "target_companies", "The user is applying to Google, Microsoft, and Flipkart for full-time roles", 0.7),
    ("work", "job_search", "target_role", "The user wants to work as a backend engineer or ML engineer", 0.7),
    ("work", "skills", "programming_languages", "The user is proficient in Python, JavaScript, Java, and C++", 0.6),
    ("work", "skills", "frameworks", "The user has experience with FastAPI, React, Spring Boot, and PyTorch", 0.6),
    ("work", "freelance", "freelance_work", "The user does freelance web development on Fiverr on weekends", 0.5),

    # --- HEALTH ---
    ("health", "allergy", "food_allergy", "The user is allergic to peanuts", 1.0),
    ("health", "allergy", "seasonal_allergy", "The user gets seasonal allergies in October and takes cetirizine", 0.7),
    ("health", "condition", "eyesight", "The user wears glasses with -2.5 prescription for both eyes", 0.6),
    ("health", "fitness", "gym_routine", "The user goes to the gym 4 times a week, focusing on strength training", 0.5),
    ("health", "fitness", "running", "The user ran a 10K marathon in December 2025 with a time of 52 minutes", 0.5),
    ("health", "diet", "dietary_preference", "The user is a non-vegetarian but avoids beef", 0.5),
    ("health", "sleep", "sleep_schedule", "The user typically sleeps at 1 AM and wakes up at 8 AM", 0.3),

    # --- PREFERENCES ---
    ("preferences", "food", "favorite_food", "The user's favorite food is butter chicken with garlic naan", 0.5),
    ("preferences", "food", "favorite_restaurant", "The user loves eating at Barbeque Nation", 0.3),
    ("preferences", "food", "favorite_drink", "The user's favorite drink is cold coffee with ice cream", 0.3),
    ("preferences", "music", "music_genre", "The user listens to hip-hop and Bollywood music", 0.5),
    ("preferences", "music", "favorite_artist", "The user's favorite music artist is AP Dhillon", 0.4),
    ("preferences", "sports", "favorite_sport", "The user enjoys watching Formula 1 racing", 0.5),
    ("preferences", "sports", "f1_team", "The user supports McLaren in Formula 1", 0.4),
    ("preferences", "sports", "cricket", "The user also plays cricket on weekends with hostel friends", 0.4),
    ("preferences", "movies", "favorite_genre", "The user prefers sci-fi and thriller movies", 0.5),
    ("preferences", "movies", "favorite_movie", "The user's all-time favorite movie is Interstellar", 0.4),
    ("preferences", "gaming", "favorite_game", "The user plays Valorant and has reached Diamond rank", 0.4),
    ("preferences", "gaming", "gaming_setup", "The user has a custom PC with RTX 3060 and Ryzen 5 5600X", 0.3),

    # --- RELATIONSHIPS ---
    ("relationships", "family", "father", "The user's father works as a civil engineer in Indore", 0.7),
    ("relationships", "family", "mother", "The user's mother is a school teacher who teaches mathematics", 0.7),
    ("relationships", "family", "sibling", "The user has a younger sister named Ananya who is in 10th grade", 0.7),
    ("relationships", "family", "pet", "The user's family has a golden retriever named Bruno", 0.5),
    ("relationships", "friends", "best_friend", "The user's best friend is Arjun who studies at IIT Bombay", 0.5),
    ("relationships", "friends", "roommate", "The user's hostel roommate is Vikram who is also a CS student", 0.4),

    # --- LIFESTYLE ---
    ("lifestyle", "travel", "recent_trip", "The user visited Goa with friends in January 2026 and loved the beaches", 0.4),
    ("lifestyle", "travel", "dream_destination", "The user dreams of visiting Japan someday for the tech culture and anime", 0.3),
    ("lifestyle", "hobby", "photography", "The user is into street photography and uses a Sony A6400 camera", 0.4),
    ("lifestyle", "hobby", "reading", "The user is currently reading Atomic Habits by James Clear", 0.3),
    ("lifestyle", "routine", "morning_routine", "The user starts every morning with black coffee and checking GitHub notifications", 0.2),
    ("lifestyle", "transport", "vehicle", "The user rides a Royal Enfield Classic 350 on campus", 0.3),

    # --- OTHER ---
    ("other", "goals", "career_goal", "The user wants to build their own AI startup within 5 years", 0.7),
    ("other", "goals", "short_term_goal", "The user is preparing for Google's coding interview in April 2026", 0.7),
    ("other", "opinion", "tech_opinion", "The user thinks Rust will eventually replace C++ for systems programming", 0.2),
    ("other", "memory", "childhood_memory", "The user's favorite childhood memory is building a treehouse with their father", 0.3),
]


async def seed():
    """Clear DB and insert all test facts with proper label embeddings."""
    import os
    from app.core.config import DB_PATH

    # Remove existing DB
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        logger.info("Removed existing database")

    init_db()
    logger.info("Initialized fresh database")

    # Cache embeddings for labels we've already seen
    label_cache: dict[str, list[float]] = {}

    async def cached_embedding(text: str) -> list[float]:
        if text not in label_cache:
            label_cache[text] = await get_embedding(text)
        return label_cache[text]

    total = len(FACTS)
    for i, (domain, category, trace, content, importance) in enumerate(FACTS):
        logger.info("[%d/%d] Inserting: %s", i + 1, total, content[:60])

        # Get embeddings — label embeddings for hierarchy, content embedding for episode
        domain_emb = await cached_embedding(domain.replace("_", " "))
        category_emb = await cached_embedding(category.replace("_", " "))
        trace_emb = await cached_embedding(trace.replace("_", " "))
        content_emb = await get_embedding(content)

        metadata = infer_metadata_from_memory(
            content=content,
            trace_label=trace,
            category_label=category,
            domain_label=domain,
        )

        insert_episode(
            domain_label=domain,
            category_label=category,
            trace_label=trace,
            content=content,
            embedding=content_emb,
            importance=importance,
            domain_embedding=domain_emb,
            category_embedding=category_emb,
            trace_embedding=trace_emb,
            entity=metadata["entity"],
            attribute=metadata["attribute"],
            value_text=metadata["value_text"],
            value_type=metadata["value_type"],
            single_valued=metadata["single_valued"],
        )

    # Rebuild internal node summaries bottom-up (trace -> category -> domain)
    # so embeddings capture the full semantic range of each subtree
    logger.info("Rebuilding internal node summaries and embeddings...")
    await rebuild_internal_nodes()

    stats = get_tree_stats()
    count = get_memory_count()
    logger.info("Seeding complete!")
    logger.info("Episodes: %d", count)
    logger.info("Tree stats: %s", stats)


if __name__ == "__main__":
    asyncio.run(seed())
