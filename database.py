
import sqlite3

from pathlib import Path
from contextlib import contextmanager


DB_PATH = Path(__file__).resolve().parent / "nexusai.db"

# Retrieve a specific conversation

def get_conversation(thread_id):

    with get_connection() as conn:

        return conn.execute("""
            SELECT thread_id, title
            FROM conversations
            WHERE thread_id = ?
        """, (thread_id,)).fetchone()



# Update an automatically generated title
# without overwriting a manually renamed title

def update_generated_title(
    thread_id,
    original_title,
    new_title
):

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE thread_id = ?
            AND title = ?
        """, (
            new_title,
            thread_id,
            original_title
        ))


# 1. Database connection

@contextmanager
def get_connection():

    conn = sqlite3.connect(str(DB_PATH), timeout=30)

    try:

        with conn:
            yield conn

    finally:

        conn.close()


# 2. Initialize conversations table

def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


# 3. Create a conversation

def create_conversation(thread_id, title):

    with get_connection() as conn:

        conn.execute("""
            INSERT OR IGNORE INTO conversations
            (thread_id, title)
            VALUES (?, ?)
        """, (thread_id, title))


# 4. Retrieve all conversations

def get_all_conversations():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT thread_id, title
            FROM conversations
            ORDER BY updated_at DESC, rowid DESC
        """).fetchall()

    return rows


# 5. Rename a conversation

def rename_conversation(thread_id, new_title):

    new_title = new_title.strip()

    if not new_title:
        raise ValueError("Title cannot be empty.")

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE thread_id = ?
        """, (new_title, thread_id))


# 6. Delete conversation metadata

def delete_conversation(thread_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM conversations
            WHERE thread_id = ?
        """, (thread_id,))


# 7. Update conversation timestamp

def update_conversation(thread_id):

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE thread_id = ?
        """, (thread_id,))


# 8. Generate default conversation title

def generate_title(user_input):

    title = " ".join(user_input.split())

    if len(title) > 35:
        return title[:35] + "..."

    return title
