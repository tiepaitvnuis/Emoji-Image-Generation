import os
import base64
import torch
import streamlit as st
import sqlite3
import hashlib
import datetime
import uuid
import json
from PIL import Image
import io
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from src.load_model import load_model
from src.generate import generate_image
from src.util import download_model_weights
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum

# Page config
st.set_page_config(
    page_title="🎨 Enhanced Stable Diffusion Demo",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== ENUMS AND DATA CLASSES ====================


class ModelType(Enum):
    DIFFUSION = "diffusion"
    AI = "ai"
    TRAINING = "training"


class ProcessingStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class UserInfo:
    userID: int
    username: str
    email: str
    loginStatus: bool = False
    createdAt: datetime.datetime = None
    lastLogin: datetime.datetime = None


@dataclass
class EmojiInfo:
    emojiID: int
    userID: int
    promptID: int
    imageData: bytes
    style: str
    resolution: int = 512
    createdDate: datetime.datetime = None
    fileSize: int = 0
    rating: Optional[int] = None
    isFavorite: bool = False

# ==================== ABSTRACT BASE CLASSES ====================


class DatabaseManager(ABC):
    """Abstract base class for database operations"""

    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def execute_query(self, query: str, params: tuple = None):
        pass

    @abstractmethod
    def close_connection(self):
        pass


class ModelManager(ABC):
    """Abstract base class for model management"""

    @abstractmethod
    def load_model(self, model_type: str):
        pass

    @abstractmethod
    def inference(self, prompt: str, **kwargs):
        pass


class UserManager(ABC):
    """Abstract base class for user management"""

    @abstractmethod
    def authenticate_user(self, username: str, password: str):
        pass

    @abstractmethod
    def create_user(self, username: str, email: str, password: str):
        pass

# ==================== CONCRETE IMPLEMENTATIONS ====================


class SQLiteDatabaseManager(DatabaseManager):
    """SQLite implementation of DatabaseManager"""

    def __init__(self, db_path: str = 'emoji_generator.db'):
        self.db_path = db_path
        self.connection = None

    def connect(self):
        self.connection = sqlite3.connect(self.db_path)
        return self.connection

    def execute_query(self, query: str, params: tuple = None):
        if not self.connection:
            self.connect()
        cursor = self.connection.cursor()
        if params:
            cursor.execute(query, params)
        else:
            cursor.execute(query)
        return cursor

    def close_connection(self):
        if self.connection:
            self.connection.close()
            self.connection = None


class EmojiUserManager(UserManager):
    """User management implementation"""

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def authenticate_user(self, username: str, password: str):
        conn = self.db_manager.connect()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT u.userID, u.username, u.email, uc.password_hash
            FROM USER u
            JOIN USER_CREDENTIALS uc ON u.userID = uc.userID
            WHERE u.username = ?
        ''', (username,))

        result = cursor.fetchone()

        if result and self._verify_password(password, result[3]):
            cursor.execute('''
                UPDATE USER SET lastLogin = ?, loginStatus = TRUE
                WHERE userID = ?
            ''', (datetime.datetime.now(), result[0]))
            conn.commit()
            conn.close()

            return True, UserInfo(
                userID=result[0],
                username=result[1],
                email=result[2]
            )

        conn.close()
        return False, None

    def create_user(self, username: str, email: str, password: str):
        conn = self.db_manager.connect()
        cursor = conn.cursor()

        try:
            cursor.execute('''
                INSERT INTO USER (username, email, createdAt)
                VALUES (?, ?, ?)
            ''', (username, email, datetime.datetime.now()))

            user_id = cursor.lastrowid

            cursor.execute('''
                INSERT INTO USER_CREDENTIALS (userID, password_hash)
                VALUES (?, ?)
            ''', (user_id, self._hash_password(password)))

            conn.commit()
            conn.close()
            return True, "Account created successfully!"
        except sqlite3.IntegrityError as e:
            conn.close()
            if "username" in str(e):
                return False, "Username already exists!"
            elif "email" in str(e):
                return False, "Email already exists!"
            else:
                return False, "Registration failed!"

    def _hash_password(self, password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    def _verify_password(self, password: str, hashed: str) -> bool:
        return hashlib.sha256(password.encode()).hexdigest() == hashed

# ==================== DATABASE SETUP ====================


def init_database():
    """Initialize SQLite database with all required tables based on ERD"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    # Enable foreign key support
    cursor.execute('PRAGMA foreign_keys = ON')

    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS USER (
            userID INTEGER PRIMARY KEY AUTOINCREMENT,
            username VARCHAR(50) UNIQUE NOT NULL,
            email VARCHAR(100) UNIQUE NOT NULL,
            loginStatus BOOLEAN DEFAULT FALSE,
            createdAt DATETIME DEFAULT CURRENT_TIMESTAMP,
            lastLogin DATETIME
        )
    ''')

    # User credentials (separate for security)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS USER_CREDENTIALS (
            userID INTEGER PRIMARY KEY,
            password_hash VARCHAR(255) NOT NULL,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # Text prompts
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS TEXT_PROMPT (
            promptID INTEGER PRIMARY KEY AUTOINCREMENT,
            userID INTEGER NOT NULL,
            content TEXT NOT NULL,
            language VARCHAR(20) DEFAULT 'en',
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            status VARCHAR(20) DEFAULT 'active',
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # Emoji Generator table (must be created before GENERATED_EMOJI)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS EMOJI_GENERATOR (
            generatorID INTEGER PRIMARY KEY AUTOINCREMENT,
            modelType VARCHAR(20) NOT NULL,
            trainingData VARCHAR(200),
            generatedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            version VARCHAR(20) DEFAULT '1.0'
        )
    ''')

    # Generated emojis (updated with proper foreign key to EMOJI_GENERATOR)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS GENERATED_EMOJI (
            emojiID INTEGER PRIMARY KEY AUTOINCREMENT,
            generatorID INTEGER,
            userID INTEGER NOT NULL,
            promptID INTEGER NOT NULL,
            imageData LONGBLOB NOT NULL,
            style VARCHAR(30) DEFAULT 'default',
            resolution INTEGER DEFAULT 512,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            fileSize INTEGER DEFAULT 0,
            rating INTEGER CHECK (rating >= 1 AND rating <= 5),
            isFavorite BOOLEAN DEFAULT FALSE,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE,
            FOREIGN KEY (promptID) REFERENCES TEXT_PROMPT(promptID) ON DELETE CASCADE,
            FOREIGN KEY (generatorID) REFERENCES EMOJI_GENERATOR(generatorID) ON DELETE SET NULL
        )
    ''')

    # Emoji collections
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS EMOJI_COLLECTION (
            collectionID INTEGER PRIMARY KEY AUTOINCREMENT,
            userID INTEGER NOT NULL,
            collectionName VARCHAR(100) NOT NULL,
            totalEmoji INTEGER DEFAULT 0,
            createdBy INTEGER NOT NULL,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            isPublic BOOLEAN DEFAULT FALSE,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE,
            FOREIGN KEY (createdBy) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # Collection emojis (many-to-many relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS COLLECTION_EMOJI (
            collectionID INTEGER NOT NULL,
            emojiID INTEGER NOT NULL,
            addedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            orderIndex INTEGER,
            PRIMARY KEY (collectionID, emojiID),
            FOREIGN KEY (collectionID) REFERENCES EMOJI_COLLECTION(collectionID) ON DELETE CASCADE,
            FOREIGN KEY (emojiID) REFERENCES GENERATED_EMOJI(emojiID) ON DELETE CASCADE
        )
    ''')

    # Prompt history
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS PROMPT_HISTORY (
            historyID INTEGER PRIMARY KEY AUTOINCREMENT,
            userID INTEGER NOT NULL,
            vocabulary TEXT,
            version VARCHAR(10),
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # AI Models table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS AI_MODELS (
            AIModelID INTEGER PRIMARY KEY AUTOINCREMENT,
            generatorID INTEGER NOT NULL,
            parameters TEXT,
            version VARCHAR(20),
            accuracy FLOAT,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (generatorID) REFERENCES EMOJI_GENERATOR(generatorID) ON DELETE CASCADE
        )
    ''')

    # Diffusion Models table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS DIFFUSION_MODELS (
            diffusionModelID INTEGER PRIMARY KEY AUTOINCREMENT,
            generatorID INTEGER NOT NULL,
            architecture TEXT,
            modelSize INTEGER,
            scheduler VARCHAR(50),
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (generatorID) REFERENCES EMOJI_GENERATOR(generatorID) ON DELETE CASCADE
        )
    ''')

    # Training Data table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS TRAINING_DATA (
            dataID INTEGER PRIMARY KEY AUTOINCREMENT,
            modelID INTEGER NOT NULL,
            textPrompt TEXT,
            imagePath TEXT,
            category VARCHAR(50),
            quality FLOAT,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (modelID) REFERENCES AI_MODELS(AIModelID) ON DELETE CASCADE
        )
    ''')

    # Image Post Processing table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS IMAGE_POST_PROCESSING (
            processingID INTEGER PRIMARY KEY AUTOINCREMENT,
            emojiID INTEGER NOT NULL,
            filterType VARCHAR(50),
            quality INTEGER,
            colorBalance VARCHAR(50),
            processedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (emojiID) REFERENCES GENERATED_EMOJI(emojiID) ON DELETE CASCADE
        )
    ''')

    # Prompt processing relationship table (new based on ERD)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS PROMPT_PROCESSING (
            promptID INTEGER NOT NULL,
            processingID INTEGER NOT NULL,
            PRIMARY KEY (promptID, processingID),
            FOREIGN KEY (promptID) REFERENCES TEXT_PROMPT(promptID) ON DELETE CASCADE,
            FOREIGN KEY (processingID) REFERENCES PROMPT_HISTORY(historyID) ON DELETE CASCADE
        )
    ''')

    # Create indexes for better performance
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_user_username ON USER(username)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_email ON USER(email)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_emoji_user ON GENERATED_EMOJI(userID)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_emoji_prompt ON GENERATED_EMOJI(promptID)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_emoji_created ON GENERATED_EMOJI(createdDate)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_collection_user ON EMOJI_COLLECTION(userID)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_prompt_user ON TEXT_PROMPT(userID)')

    # Insert default emoji generator if not exists
    cursor.execute('SELECT COUNT(*) FROM EMOJI_GENERATOR')
    if cursor.fetchone()[0] == 0:
        cursor.execute('''
            INSERT INTO EMOJI_GENERATOR (modelType, trainingData, version)
            VALUES ('diffusion', 'stable_diffusion_dataset', '1.0')
        ''')

    conn.commit()
    conn.close()


def hash_password(password):
    """Hash password with salt"""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password, hashed):
    """Verify password against hash"""
    return hashlib.sha256(password.encode()).hexdigest() == hashed


def create_user(username, email, password):
    """Create new user account"""
    user_manager = EmojiUserManager(SQLiteDatabaseManager())
    return user_manager.create_user(username, email, password)


def authenticate_user(username, password):
    """Authenticate user login"""
    user_manager = EmojiUserManager(SQLiteDatabaseManager())
    success, user_data = user_manager.authenticate_user(username, password)
    if success:
        return True, {
            'userID': user_data.userID,
            'username': user_data.username,
            'email': user_data.email
        }
    return False, None


def logout_user(user_id):
    """Update user logout status"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()
    cursor.execute(
        'UPDATE USER SET loginStatus = FALSE WHERE userID = ?', (user_id,))
    conn.commit()
    conn.close()


def save_generated_emoji(user_id, prompt_id, image, style="default", rating=None, is_favorite=False):
    """Save generated emoji to database with proper generator relationship"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    # Get default generator ID
    cursor.execute('SELECT generatorID FROM EMOJI_GENERATOR LIMIT 1')
    generator_result = cursor.fetchone()
    generator_id = generator_result[0] if generator_result else None

    # Convert to PIL Image if it's numpy array
    if isinstance(image, np.ndarray):
        if image.dtype == np.float32 or image.dtype == np.float64:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        elif image.dtype != np.uint8:
            image = image.astype(np.uint8)

        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image, mode='RGB')
        elif len(image.shape) == 3 and image.shape[2] == 4:
            pil_image = Image.fromarray(image, mode='RGBA')
        elif len(image.shape) == 2:
            pil_image = Image.fromarray(image, mode='L')
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
    else:
        pil_image = image

    # Convert PIL Image to bytes
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()

    cursor.execute('''
        INSERT INTO GENERATED_EMOJI 
        (generatorID, userID, promptID, imageData, style, fileSize, rating, isFavorite)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (generator_id, user_id, prompt_id, img_byte_arr, style, len(img_byte_arr), rating, is_favorite))

    emoji_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return emoji_id


def save_prompt(user_id, content, language="en"):
    """Save text prompt to database"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO TEXT_PROMPT (userID, content, language)
        VALUES (?, ?, ?)
    ''', (user_id, content, language))

    prompt_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return prompt_id


def get_user_emojis(user_id, limit=50):
    """Get user's generated emojis with prompts and generator info"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        SELECT e.emojiID, e.imageData, e.createdDate, e.rating, e.isFavorite,
               p.content as prompt, e.style, e.fileSize, eg.modelType, eg.version
        FROM GENERATED_EMOJI e
        JOIN TEXT_PROMPT p ON e.promptID = p.promptID
        LEFT JOIN EMOJI_GENERATOR eg ON e.generatorID = eg.generatorID
        WHERE e.userID = ?
        ORDER BY e.createdDate DESC
        LIMIT ?
    ''', (user_id, limit))

    results = cursor.fetchall()
    conn.close()
    return results


def create_collection(user_id, collection_name, is_public=False):
    """Create new emoji collection"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO EMOJI_COLLECTION (userID, collectionName, createdBy, isPublic)
        VALUES (?, ?, ?, ?)
    ''', (user_id, collection_name, user_id, is_public))

    collection_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return collection_id


def get_user_collections(user_id):
    """Get user's collections"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        SELECT collectionID, collectionName, totalEmoji, createdDate, isPublic
        FROM EMOJI_COLLECTION
        WHERE userID = ?
        ORDER BY createdDate DESC
    ''', (user_id,))

    results = cursor.fetchall()
    conn.close()
    return results


def add_emoji_to_collection(collection_id, emoji_id):
    """Add emoji to collection"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    try:
        # Get next order index
        cursor.execute('''
            SELECT COALESCE(MAX(orderIndex), 0) + 1 
            FROM COLLECTION_EMOJI 
            WHERE collectionID = ?
        ''', (collection_id,))
        order_index = cursor.fetchone()[0]

        cursor.execute('''
            INSERT INTO COLLECTION_EMOJI (collectionID, emojiID, orderIndex)
            VALUES (?, ?, ?)
        ''', (collection_id, emoji_id, order_index))

        cursor.execute('''
            UPDATE EMOJI_COLLECTION 
            SET totalEmoji = (
                SELECT COUNT(*) FROM COLLECTION_EMOJI 
                WHERE collectionID = ?
            )
            WHERE collectionID = ?
        ''', (collection_id, collection_id))

        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False


def update_emoji_rating(emoji_id, rating):
    """Update emoji rating"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        UPDATE GENERATED_EMOJI 
        SET rating = ?
        WHERE emojiID = ?
    ''', (rating, emoji_id))

    conn.commit()
    conn.close()


def toggle_emoji_favorite(emoji_id):
    """Toggle emoji favorite status"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        UPDATE GENERATED_EMOJI 
        SET isFavorite = NOT isFavorite
        WHERE emojiID = ?
    ''', (emoji_id,))

    conn.commit()
    conn.close()


def get_analytics_data(user_id):
    """Get analytics data for Power BI style dashboard"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    # Generation statistics with generator info
    cursor.execute('''
        SELECT 
            DATE(e.createdDate) as date,
            COUNT(*) as count,
            AVG(e.rating) as avg_rating,
            eg.modelType
        FROM GENERATED_EMOJI e
        LEFT JOIN EMOJI_GENERATOR eg ON e.generatorID = eg.generatorID
        WHERE e.userID = ? AND e.createdDate >= datetime('now', '-30 days')
        GROUP BY DATE(e.createdDate), eg.modelType
        ORDER BY date
    ''', (user_id,))
    daily_stats = cursor.fetchall()

    # Style distribution
    cursor.execute('''
        SELECT style, COUNT(*) as count
        FROM GENERATED_EMOJI 
        WHERE userID = ?
        GROUP BY style
    ''', (user_id,))
    style_stats = cursor.fetchall()

    # Rating distribution
    cursor.execute('''
        SELECT rating, COUNT(*) as count
        FROM GENERATED_EMOJI 
        WHERE userID = ? AND rating IS NOT NULL
        GROUP BY rating
    ''', (user_id,))
    rating_stats = cursor.fetchall()

    # Model type usage
    cursor.execute('''
        SELECT eg.modelType, COUNT(*) as count
        FROM GENERATED_EMOJI e
        LEFT JOIN EMOJI_GENERATOR eg ON e.generatorID = eg.generatorID
        WHERE e.userID = ?
        GROUP BY eg.modelType
    ''', (user_id,))
    model_stats = cursor.fetchall()

    conn.close()
    return daily_stats, style_stats, rating_stats, model_stats


def create_emoji_generator(model_type, training_data, version="1.0"):
    """Create new emoji generator record"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO EMOJI_GENERATOR (modelType, trainingData, version)
        VALUES (?, ?, ?)
    ''', (model_type, training_data, version))

    generator_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return generator_id


def save_ai_model(generator_id, parameters, version, accuracy):
    """Save AI model information"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO AI_MODELS (generatorID, parameters, version, accuracy)
        VALUES (?, ?, ?, ?)
    ''', (generator_id, parameters, version, accuracy))

    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return model_id


def save_diffusion_model(generator_id, architecture, model_size, scheduler):
    """Save diffusion model information"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO DIFFUSION_MODELS (generatorID, architecture, modelSize, scheduler)
        VALUES (?, ?, ?, ?)
    ''', (generator_id, architecture, model_size, scheduler))

    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return model_id


def save_training_data(model_id, text_prompt, image_path, category, quality):
    """Save training data record"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO TRAINING_DATA (modelID, textPrompt, imagePath, category, quality)
        VALUES (?, ?, ?, ?, ?)
    ''', (model_id, text_prompt, image_path, category, quality))

    data_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return data_id


def save_post_processing(emoji_id, filter_type, quality, color_balance):
    """Save post-processing information"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO IMAGE_POST_PROCESSING (emojiID, filterType, quality, colorBalance)
        VALUES (?, ?, ?, ?)
    ''', (emoji_id, filter_type, quality, color_balance))

    processing_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return processing_id


def save_prompt_history(user_id, vocabulary, version):
    """Save prompt history"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO PROMPT_HISTORY (userID, vocabulary, version)
        VALUES (?, ?, ?)
    ''', (user_id, vocabulary, version))

    history_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return history_id


def link_prompt_to_history(prompt_id, history_id):
    """Link prompt to history processing"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    try:
        cursor.execute('''
            INSERT INTO PROMPT_PROCESSING (promptID, processingID)
            VALUES (?, ?)
        ''', (prompt_id, history_id))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False

# UI Components


def image_to_base64(image_path):
    """Convert image to base64 string"""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        return None


def bytes_to_image(image_bytes):
    """Convert bytes to PIL Image"""
    return Image.open(io.BytesIO(image_bytes))


@st.cache_resource
def load_models():
    """Load models with caching to avoid reloading on every run"""
    if not os.path.exists("weights"):
        with st.spinner("Downloading model weights..."):
            download_model_weights()

    with st.spinner("Loading models..."):
        return load_model()


def inference(prompt):
    """Generate image from prompt"""
    try:
        image = generate_image(
            prompt,
            diffusion=st.session_state.diffusion,
            vae=st.session_state.vae,
            text_encoder=st.session_state.clip,
            scheduler=st.session_state.noise_scheduler,
            num_inference_steps=100,
            seed=None,
            device='cuda' if torch.cuda.is_available() else 'cpu',
        )

        if isinstance(image, np.ndarray):
            if image.dtype == np.float32 or image.dtype == np.float64:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)

            if len(image.shape) == 3 and image.shape[2] == 3:
                image = Image.fromarray(image, mode='RGB')
            elif len(image.shape) == 3 and image.shape[2] == 4:
                image = Image.fromarray(image, mode='RGBA')
            elif len(image.shape) == 2:
                image = Image.fromarray(image, mode='L')

        return image
    except Exception as e:
        st.error(f"Error generating image: {str(e)}")
        return None


def login_page():
    """Login/Register page"""
    st.markdown("## 🔐 Login / Register")

    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        st.markdown("### Login to Your Account")
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

            if submit:
                if username and password:
                    success, user_data = authenticate_user(username, password)
                    if success:
                        st.session_state.user = user_data
                        st.session_state.logged_in = True
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password!")
                else:
                    st.error("Please fill in all fields!")

    with tab2:
        st.markdown("### Create New Account")
        with st.form("register_form"):
            new_username = st.text_input("Username", key="reg_username")
            new_email = st.text_input("Email", key="reg_email")
            new_password = st.text_input(
                "Password", type="password", key="reg_password")
            confirm_password = st.text_input(
                "Confirm Password", type="password")
            submit_reg = st.form_submit_button("Register")

            if submit_reg:
                if new_username and new_email and new_password and confirm_password:
                    if new_password == confirm_password:
                        success, message = create_user(
                            new_username, new_email, new_password)
                        if success:
                            st.success(message)
                        else:
                            st.error(message)
                    else:
                        st.error("Passwords do not match!")
                else:
                    st.error("Please fill in all fields!")


# Page config
st.set_page_config(
    page_title="🎨 Enhanced Stable Diffusion Demo",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== ENUMS AND DATA CLASSES ====================


class ModelType(Enum):
    DIFFUSION = "diffusion"
    AI = "ai"
    TRAINING = "training"


class ProcessingStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class UserInfo:
    userID: int
    username: str
    email: str
    loginStatus: bool = False
    createdAt: datetime.datetime = None
    lastLogin: datetime.datetime = None


@dataclass
class EmojiInfo:
    emojiID: int
    userID: int
    promptID: int
    imageData: bytes
    style: str
    resolution: int = 512
    createdDate: datetime.datetime = None
    fileSize: int = 0
    rating: Optional[int] = None
    isFavorite: bool = False

# ==================== ABSTRACT BASE CLASSES ====================


class DatabaseManager(ABC):
    """Abstract base class for database operations"""

    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def execute_query(self, query: str, params: tuple = None):
        pass

    @abstractmethod
    def close_connection(self):
        pass


class ModelManager(ABC):
    """Abstract base class for model management"""

    @abstractmethod
    def load_model(self, model_type: str):
        pass

    @abstractmethod
    def inference(self, prompt: str, **kwargs):
        pass


class UserManager(ABC):
    """Abstract base class for user management"""

    @abstractmethod
    def authenticate_user(self, username: str, password: str):
        pass

    @abstractmethod
    def create_user(self, username: str, email: str, password: str):
        pass

# ==================== CONCRETE IMPLEMENTATIONS ====================


class SQLiteDatabaseManager(DatabaseManager):
    """SQLite implementation of DatabaseManager"""

    def __init__(self, db_path: str = 'emoji_generator.db'):
        self.db_path = db_path
        self.connection = None

    def connect(self):
        self.connection = sqlite3.connect(self.db_path)
        return self.connection

    def execute_query(self, query: str, params: tuple = None):
        if not self.connection:
            self.connect()
        cursor = self.connection.cursor()
        if params:
            cursor.execute(query, params)
        else:
            cursor.execute(query)
        return cursor

    def close_connection(self):
        if self.connection:
            self.connection.close()
            self.connection = None


class EmojiUserManager(UserManager):
    """User management implementation"""

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def authenticate_user(self, username: str, password: str):
        conn = self.db_manager.connect()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT u.userID, u.username, u.email, uc.password_hash
            FROM USER u
            JOIN USER_CREDENTIALS uc ON u.userID = uc.userID
            WHERE u.username = ?
        ''', (username,))

        result = cursor.fetchone()

        if result and self._verify_password(password, result[3]):
            cursor.execute('''
                UPDATE USER SET lastLogin = ?, loginStatus = TRUE
                WHERE userID = ?
            ''', (datetime.datetime.now(), result[0]))
            conn.commit()
            conn.close()

            return True, UserInfo(
                userID=result[0],
                username=result[1],
                email=result[2]
            )

        conn.close()
        return False, None

    def create_user(self, username: str, email: str, password: str):
        conn = self.db_manager.connect()
        cursor = conn.cursor()

        try:
            cursor.execute('''
                INSERT INTO USER (username, email, createdAt)
                VALUES (?, ?, ?)
            ''', (username, email, datetime.datetime.now()))

            user_id = cursor.lastrowid

            cursor.execute('''
                INSERT INTO USER_CREDENTIALS (userID, password_hash)
                VALUES (?, ?)
            ''', (user_id, self._hash_password(password)))

            conn.commit()
            conn.close()
            return True, "Account created successfully!"
        except sqlite3.IntegrityError as e:
            conn.close()
            if "username" in str(e):
                return False, "Username already exists!"
            elif "email" in str(e):
                return False, "Email already exists!"
            else:
                return False, "Registration failed!"

    def _hash_password(self, password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    def _verify_password(self, password: str, hashed: str) -> bool:
        return hashlib.sha256(password.encode()).hexdigest() == hashed

# ==================== DATABASE SETUP ====================


def init_database():
    """Initialize SQLite database with all required tables based on ERD"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    # Enable foreign key support
    cursor.execute('PRAGMA foreign_keys = ON')

    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS USER (
            userID INTEGER PRIMARY KEY AUTOINCREMENT,
            username VARCHAR(50) UNIQUE NOT NULL,
            email VARCHAR(100) UNIQUE NOT NULL,
            loginStatus BOOLEAN DEFAULT FALSE,
            createdAt DATETIME DEFAULT CURRENT_TIMESTAMP,
            lastLogin DATETIME
        )
    ''')

    # User credentials (separate for security)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS USER_CREDENTIALS (
            userID INTEGER PRIMARY KEY,
            password_hash VARCHAR(255) NOT NULL,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # Text prompts
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS TEXT_PROMPT (
            promptID INTEGER PRIMARY KEY AUTOINCREMENT,
            userID INTEGER NOT NULL,
            content TEXT NOT NULL,
            language VARCHAR(20) DEFAULT 'en',
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            status VARCHAR(20) DEFAULT 'active',
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # Emoji Generator table (must be created before GENERATED_EMOJI)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS EMOJI_GENERATOR (
            generatorID INTEGER PRIMARY KEY AUTOINCREMENT,
            modelType VARCHAR(20) NOT NULL,
            trainingData VARCHAR(200),
            generatedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            version VARCHAR(20) DEFAULT '1.0'
        )
    ''')

    # Generated emojis (updated with proper foreign key to EMOJI_GENERATOR)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS GENERATED_EMOJI (
            emojiID INTEGER PRIMARY KEY AUTOINCREMENT,
            generatorID INTEGER,
            userID INTEGER NOT NULL,
            promptID INTEGER NOT NULL,
            imageData LONGBLOB NOT NULL,
            style VARCHAR(30) DEFAULT 'default',
            resolution INTEGER DEFAULT 512,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            fileSize INTEGER DEFAULT 0,
            rating INTEGER CHECK (rating >= 1 AND rating <= 5),
            isFavorite BOOLEAN DEFAULT FALSE,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE,
            FOREIGN KEY (promptID) REFERENCES TEXT_PROMPT(promptID) ON DELETE CASCADE,
            FOREIGN KEY (generatorID) REFERENCES EMOJI_GENERATOR(generatorID) ON DELETE SET NULL
        )
    ''')

    # Emoji collections
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS EMOJI_COLLECTION (
            collectionID INTEGER PRIMARY KEY AUTOINCREMENT,
            userID INTEGER NOT NULL,
            collectionName VARCHAR(100) NOT NULL,
            totalEmoji INTEGER DEFAULT 0,
            createdBy INTEGER NOT NULL,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            isPublic BOOLEAN DEFAULT FALSE,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE,
            FOREIGN KEY (createdBy) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # Collection emojis (many-to-many relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS COLLECTION_EMOJI (
            collectionID INTEGER NOT NULL,
            emojiID INTEGER NOT NULL,
            addedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            orderIndex INTEGER,
            PRIMARY KEY (collectionID, emojiID),
            FOREIGN KEY (collectionID) REFERENCES EMOJI_COLLECTION(collectionID) ON DELETE CASCADE,
            FOREIGN KEY (emojiID) REFERENCES GENERATED_EMOJI(emojiID) ON DELETE CASCADE
        )
    ''')

    # Prompt history
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS PROMPT_HISTORY (
            historyID INTEGER PRIMARY KEY AUTOINCREMENT,
            userID INTEGER NOT NULL,
            vocabulary TEXT,
            version VARCHAR(10),
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (userID) REFERENCES USER(userID) ON DELETE CASCADE
        )
    ''')

    # AI Models table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS AI_MODELS (
            AIModelID INTEGER PRIMARY KEY AUTOINCREMENT,
            generatorID INTEGER NOT NULL,
            parameters TEXT,
            version VARCHAR(20),
            accuracy FLOAT,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (generatorID) REFERENCES EMOJI_GENERATOR(generatorID) ON DELETE CASCADE
        )
    ''')

    # Diffusion Models table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS DIFFUSION_MODELS (
            diffusionModelID INTEGER PRIMARY KEY AUTOINCREMENT,
            generatorID INTEGER NOT NULL,
            architecture TEXT,
            modelSize INTEGER,
            scheduler VARCHAR(50),
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (generatorID) REFERENCES EMOJI_GENERATOR(generatorID) ON DELETE CASCADE
        )
    ''')

    # Training Data table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS TRAINING_DATA (
            dataID INTEGER PRIMARY KEY AUTOINCREMENT,
            modelID INTEGER NOT NULL,
            textPrompt TEXT,
            imagePath TEXT,
            category VARCHAR(50),
            quality FLOAT,
            createdDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (modelID) REFERENCES AI_MODELS(AIModelID) ON DELETE CASCADE
        )
    ''')

    # Image Post Processing table (with proper foreign key relationship)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS IMAGE_POST_PROCESSING (
            processingID INTEGER PRIMARY KEY AUTOINCREMENT,
            emojiID INTEGER NOT NULL,
            filterType VARCHAR(50),
            quality INTEGER,
            colorBalance VARCHAR(50),
            processedDate DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (emojiID) REFERENCES GENERATED_EMOJI(emojiID) ON DELETE CASCADE
        )
    ''')

    # Prompt processing relationship table (new based on ERD)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS PROMPT_PROCESSING (
            promptID INTEGER NOT NULL,
            processingID INTEGER NOT NULL,
            PRIMARY KEY (promptID, processingID),
            FOREIGN KEY (promptID) REFERENCES TEXT_PROMPT(promptID) ON DELETE CASCADE,
            FOREIGN KEY (processingID) REFERENCES PROMPT_HISTORY(historyID) ON DELETE CASCADE
        )
    ''')

    # Create indexes for better performance
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_user_username ON USER(username)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_email ON USER(email)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_emoji_user ON GENERATED_EMOJI(userID)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_emoji_prompt ON GENERATED_EMOJI(promptID)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_emoji_created ON GENERATED_EMOJI(createdDate)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_collection_user ON EMOJI_COLLECTION(userID)')
    cursor.execute(
        'CREATE INDEX IF NOT EXISTS idx_prompt_user ON TEXT_PROMPT(userID)')

    # Insert default emoji generator if not exists
    cursor.execute('SELECT COUNT(*) FROM EMOJI_GENERATOR')
    if cursor.fetchone()[0] == 0:
        cursor.execute('''
            INSERT INTO EMOJI_GENERATOR (modelType, trainingData, version)
            VALUES ('diffusion', 'stable_diffusion_dataset', '1.0')
        ''')

    conn.commit()
    conn.close()


def hash_password(password):
    """Hash password with salt"""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password, hashed):
    """Verify password against hash"""
    return hashlib.sha256(password.encode()).hexdigest() == hashed


def create_user(username, email, password):
    """Create new user account"""
    user_manager = EmojiUserManager(SQLiteDatabaseManager())
    return user_manager.create_user(username, email, password)


def authenticate_user(username, password):
    """Authenticate user login"""
    user_manager = EmojiUserManager(SQLiteDatabaseManager())
    success, user_data = user_manager.authenticate_user(username, password)
    if success:
        return True, {
            'userID': user_data.userID,
            'username': user_data.username,
            'email': user_data.email
        }
    return False, None


def logout_user(user_id):
    """Update user logout status"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()
    cursor.execute(
        'UPDATE USER SET loginStatus = FALSE WHERE userID = ?', (user_id,))
    conn.commit()
    conn.close()


def save_generated_emoji(user_id, prompt_id, image, style="default", rating=None, is_favorite=False):
    """Save generated emoji to database with proper generator relationship"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    # Get default generator ID
    cursor.execute('SELECT generatorID FROM EMOJI_GENERATOR LIMIT 1')
    generator_result = cursor.fetchone()
    generator_id = generator_result[0] if generator_result else None

    # Convert to PIL Image if it's numpy array
    if isinstance(image, np.ndarray):
        if image.dtype == np.float32 or image.dtype == np.float64:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        elif image.dtype != np.uint8:
            image = image.astype(np.uint8)

        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image, mode='RGB')
        elif len(image.shape) == 3 and image.shape[2] == 4:
            pil_image = Image.fromarray(image, mode='RGBA')
        elif len(image.shape) == 2:
            pil_image = Image.fromarray(image, mode='L')
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
    else:
        pil_image = image

    # Convert PIL Image to bytes
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()

    cursor.execute('''
        INSERT INTO GENERATED_EMOJI 
        (generatorID, userID, promptID, imageData, style, fileSize, rating, isFavorite)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (generator_id, user_id, prompt_id, img_byte_arr, style, len(img_byte_arr), rating, is_favorite))

    emoji_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return emoji_id


def save_prompt(user_id, content, language="en"):
    """Save text prompt to database"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO TEXT_PROMPT (userID, content, language)
        VALUES (?, ?, ?)
    ''', (user_id, content, language))

    prompt_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return prompt_id


def get_user_emojis(user_id, limit=50):
    """Get user's generated emojis with prompts and generator info"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        SELECT e.emojiID, e.imageData, e.createdDate, e.rating, e.isFavorite,
               p.content as prompt, e.style, e.fileSize, eg.modelType, eg.version
        FROM GENERATED_EMOJI e
        JOIN TEXT_PROMPT p ON e.promptID = p.promptID
        LEFT JOIN EMOJI_GENERATOR eg ON e.generatorID = eg.generatorID
        WHERE e.userID = ?
        ORDER BY e.createdDate DESC
        LIMIT ?
    ''', (user_id, limit))

    results = cursor.fetchall()
    conn.close()
    return results


def create_collection(user_id, collection_name, is_public=False):
    """Create new emoji collection"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO EMOJI_COLLECTION (userID, collectionName, createdBy, isPublic)
        VALUES (?, ?, ?, ?)
    ''', (user_id, collection_name, user_id, is_public))

    collection_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return collection_id


def get_user_collections(user_id):
    """Get user's collections"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        SELECT collectionID, collectionName, totalEmoji, createdDate, isPublic
        FROM EMOJI_COLLECTION
        WHERE userID = ?
        ORDER BY createdDate DESC
    ''', (user_id,))

    results = cursor.fetchall()
    conn.close()
    return results


def add_emoji_to_collection(collection_id, emoji_id):
    """Add emoji to collection"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    try:
        # Get next order index
        cursor.execute('''
            SELECT COALESCE(MAX(orderIndex), 0) + 1 
            FROM COLLECTION_EMOJI 
            WHERE collectionID = ?
        ''', (collection_id,))
        order_index = cursor.fetchone()[0]

        cursor.execute('''
            INSERT INTO COLLECTION_EMOJI (collectionID, emojiID, orderIndex)
            VALUES (?, ?, ?)
        ''', (collection_id, emoji_id, order_index))

        cursor.execute('''
            UPDATE EMOJI_COLLECTION 
            SET totalEmoji = (
                SELECT COUNT(*) FROM COLLECTION_EMOJI 
                WHERE collectionID = ?
            )
            WHERE collectionID = ?
        ''', (collection_id, collection_id))

        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False


def update_emoji_rating(emoji_id, rating):
    """Update emoji rating"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        UPDATE GENERATED_EMOJI 
        SET rating = ?
        WHERE emojiID = ?
    ''', (rating, emoji_id))

    conn.commit()
    conn.close()


def toggle_emoji_favorite(emoji_id):
    """Toggle emoji favorite status"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        UPDATE GENERATED_EMOJI 
        SET isFavorite = NOT isFavorite
        WHERE emojiID = ?
    ''', (emoji_id,))

    conn.commit()
    conn.close()


def get_analytics_data(user_id):
    """Get analytics data for Power BI style dashboard"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    # Generation statistics with generator info
    cursor.execute('''
        SELECT 
            DATE(e.createdDate) as date,
            COUNT(*) as count,
            AVG(e.rating) as avg_rating,
            eg.modelType
        FROM GENERATED_EMOJI e
        LEFT JOIN EMOJI_GENERATOR eg ON e.generatorID = eg.generatorID
        WHERE e.userID = ? AND e.createdDate >= datetime('now', '-30 days')
        GROUP BY DATE(e.createdDate), eg.modelType
        ORDER BY date
    ''', (user_id,))
    daily_stats = cursor.fetchall()

    # Style distribution
    cursor.execute('''
        SELECT style, COUNT(*) as count
        FROM GENERATED_EMOJI 
        WHERE userID = ?
        GROUP BY style
    ''', (user_id,))
    style_stats = cursor.fetchall()

    # Rating distribution
    cursor.execute('''
        SELECT rating, COUNT(*) as count
        FROM GENERATED_EMOJI 
        WHERE userID = ? AND rating IS NOT NULL
        GROUP BY rating
    ''', (user_id,))
    rating_stats = cursor.fetchall()

    # Model type usage
    cursor.execute('''
        SELECT eg.modelType, COUNT(*) as count
        FROM GENERATED_EMOJI e
        LEFT JOIN EMOJI_GENERATOR eg ON e.generatorID = eg.generatorID
        WHERE e.userID = ?
        GROUP BY eg.modelType
    ''', (user_id,))
    model_stats = cursor.fetchall()

    conn.close()
    return daily_stats, style_stats, rating_stats, model_stats


def create_emoji_generator(model_type, training_data, version="1.0"):
    """Create new emoji generator record"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO EMOJI_GENERATOR (modelType, trainingData, version)
        VALUES (?, ?, ?)
    ''', (model_type, training_data, version))

    generator_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return generator_id


def save_ai_model(generator_id, parameters, version, accuracy):
    """Save AI model information"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO AI_MODELS (generatorID, parameters, version, accuracy)
        VALUES (?, ?, ?, ?)
    ''', (generator_id, parameters, version, accuracy))

    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return model_id


def save_diffusion_model(generator_id, architecture, model_size, scheduler):
    """Save diffusion model information"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO DIFFUSION_MODELS (generatorID, architecture, modelSize, scheduler)
        VALUES (?, ?, ?, ?)
    ''', (generator_id, architecture, model_size, scheduler))

    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return model_id


def save_training_data(model_id, text_prompt, image_path, category, quality):
    """Save training data record"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO TRAINING_DATA (modelID, textPrompt, imagePath, category, quality)
        VALUES (?, ?, ?, ?, ?)
    ''', (model_id, text_prompt, image_path, category, quality))

    data_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return data_id


def save_post_processing(emoji_id, filter_type, quality, color_balance):
    """Save post-processing information"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO IMAGE_POST_PROCESSING (emojiID, filterType, quality, colorBalance)
        VALUES (?, ?, ?, ?)
    ''', (emoji_id, filter_type, quality, color_balance))

    processing_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return processing_id


def save_prompt_history(user_id, vocabulary, version):
    """Save prompt history"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO PROMPT_HISTORY (userID, vocabulary, version)
        VALUES (?, ?, ?)
    ''', (user_id, vocabulary, version))

    history_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return history_id


def link_prompt_to_history(prompt_id, history_id):
    """Link prompt to history processing"""
    conn = sqlite3.connect('emoji_generator.db')
    cursor = conn.cursor()

    try:
        cursor.execute('''
            INSERT INTO PROMPT_PROCESSING (promptID, processingID)
            VALUES (?, ?)
        ''', (prompt_id, history_id))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False

# UI Components


def image_to_base64(image_path):
    """Convert image to base64 string"""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        return None


def bytes_to_image(image_bytes):
    """Convert bytes to PIL Image"""
    return Image.open(io.BytesIO(image_bytes))


@st.cache_resource
def load_models():
    """Load models with caching to avoid reloading on every run"""
    if not os.path.exists("weights"):
        with st.spinner("Downloading model weights..."):
            download_model_weights()

    with st.spinner("Loading models..."):
        return load_model()


def inference(prompt):
    """Generate image from prompt"""
    try:
        image = generate_image(
            prompt,
            diffusion=st.session_state.diffusion,
            vae=st.session_state.vae,
            text_encoder=st.session_state.clip,
            scheduler=st.session_state.noise_scheduler,
            num_inference_steps=100,
            seed=None,
            device='cuda' if torch.cuda.is_available() else 'cpu',
        )

        if isinstance(image, np.ndarray):
            if image.dtype == np.float32 or image.dtype == np.float64:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)

            if len(image.shape) == 3 and image.shape[2] == 3:
                image = Image.fromarray(image, mode='RGB')
            elif len(image.shape) == 3 and image.shape[2] == 4:
                image = Image.fromarray(image, mode='RGBA')
            elif len(image.shape) == 2:
                image = Image.fromarray(image, mode='L')

        return image
    except Exception as e:
        st.error(f"Error generating image: {str(e)}")
        return None


def login_page():
    """Login/Register page"""
    st.markdown("## 🔐 Login / Register")

    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        st.markdown("### Login to Your Account")
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

            if submit:
                if username and password:
                    success, user_data = authenticate_user(username, password)
                    if success:
                        st.session_state.user = user_data
                        st.session_state.logged_in = True
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password!")
                else:
                    st.error("Please fill in all fields!")

    with tab2:
        st.markdown("### Create New Account")
        with st.form("register_form"):
            new_username = st.text_input("Username", key="reg_username")
            new_email = st.text_input("Email", key="reg_email")
            new_password = st.text_input(
                "Password", type="password", key="reg_password")
            confirm_password = st.text_input(
                "Confirm Password", type="password")
            submit_reg = st.form_submit_button("Register")

            if submit_reg:
                if new_username and new_email and new_password and confirm_password:
                    if new_password == confirm_password:
                        success, message = create_user(
                            new_username, new_email, new_password)
                        if success:
                            st.success(message)
                        else:
                            st.error(message)
                    else:
                        st.error("Passwords do not match!")
                else:
                    st.error("Please fill in all fields!")


def create_header():
    """Create the header section"""
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .header-content {
        display: flex;
        align-items: center;
        justify-content: space-between;
        color: white;
    }
    .user-info {
        text-align: right;
        color: white;
    }
    .generate-btn {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4) !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.2rem !important;
        border-radius: 10px !important;
        font-weight: bold !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="main-header">
        <div class="header-content">
            <div>
                <h1>🎨 AI-Powered Emoji Generation</h1>
                <p>🖼️ Develop by Group 1</p>
            </div>
            <div class="user-info">
                <h3>👋 Welcome, {st.session_state.user['username']}!</h3>
                <p>🚀 Start creating amazing emojis</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def emoji_gallery():
    """Display user's emoji gallery"""
    st.markdown("### 🖼️ Your Emoji Gallery")

    emojis = get_user_emojis(st.session_state.user['userID'])

    if not emojis:
        st.info("No emojis generated yet. Start creating some!")
        return

    # Display emojis in grid
    cols = st.columns(4)
    for i, emoji_data in enumerate(emojis):
        emoji_id, image_bytes, created_date, rating, is_favorite, prompt, style, file_size = emoji_data

        with cols[i % 4]:
            image = bytes_to_image(image_bytes)
            st.image(image, caption=f"Prompt: {prompt[:30]}...")

            # Rating and favorite
            col1, col2, col3 = st.columns(3)
            with col1:
                new_rating = st.selectbox("⭐", [1, 2, 3, 4, 5],
                                          index=(rating-1) if rating else 0,
                                          key=f"rating_{emoji_id}")
                if st.button("Rate", key=f"rate_btn_{emoji_id}"):
                    update_emoji_rating(emoji_id, new_rating)
                    st.success("Rating updated!")
                    st.rerun()

            with col2:
                if st.button("❤️" if is_favorite else "🤍", key=f"fav_{emoji_id}"):
                    toggle_emoji_favorite(emoji_id)
                    st.rerun()

            with col3:
                if st.button("📥", key=f"download_{emoji_id}"):
                    st.download_button(
                        label="Download",
                        data=image_bytes,
                        file_name=f"emoji_{emoji_id}.png",
                        mime="image/png",
                        key=f"dl_{emoji_id}"
                    )


def collections_manager():
    """Manage emoji collections"""
    st.markdown("### 📚 Collections Manager")

    # Create new collection
    with st.expander("➕ Create New Collection"):
        col_name = st.text_input("Collection Name")
        is_public = st.checkbox("Make Public")
        if st.button("Create Collection"):
            if col_name:
                collection_id = create_collection(
                    st.session_state.user['userID'], col_name, is_public)
                st.success(f"Collection '{col_name}' created!")
                st.rerun()

    # Display existing collections
    collections = get_user_collections(st.session_state.user['userID'])

    for collection in collections:
        collection_id, name, total_emojis, created_date, is_public = collection
        with st.expander(f"📁 {name} ({total_emojis} emojis)"):
            st.write(f"Created: {created_date}")
            st.write(f"Public: {'Yes' if is_public else 'No'}")

            # Add emoji to collection functionality would go here
            st.info("Emoji management interface would be implemented here")


def analytics_dashboard():
    """Power BI style analytics dashboard"""
    st.markdown("### 📊 Analysis Dashboard")

    daily_stats, style_stats, rating_stats = get_analytics_data(
        st.session_state.user['userID'])

    # Daily generation chart
    if daily_stats:
        df_daily = pd.DataFrame(daily_stats, columns=[
                                'date', 'count', 'avg_rating'])

        col1, col2 = st.columns(2)

        with col1:
            fig_daily = px.line(df_daily, x='date', y='count',
                                title='Daily Emoji Generation')
            st.plotly_chart(fig_daily, use_container_width=True)

        with col2:
            fig_rating = px.line(df_daily, x='date', y='avg_rating',
                                 title='Average Daily Rating')
            st.plotly_chart(fig_rating, use_container_width=True)

    # Style distribution
    if style_stats:
        df_style = pd.DataFrame(style_stats, columns=['style', 'count'])
        fig_style = px.pie(df_style, values='count', names='style',
                           title='Style Distribution')
        st.plotly_chart(fig_style, use_container_width=True)

    # Rating distribution
    if rating_stats:
        df_rating = pd.DataFrame(rating_stats, columns=['rating', 'count'])
        fig_rating_dist = px.bar(df_rating, x='rating', y='count',
                                 title='Rating Distribution')
        st.plotly_chart(fig_rating_dist, use_container_width=True)


def main():
    # Initialize database
    init_database()

    # Check if user is logged in
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        login_page()
        return

    # Sidebar navigation
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.user['username']}")

        page = st.selectbox("Navigation", [
            "🎨 Generate Emoji",
            "🖼️ Gallery",
            "📚 Collections",
            "📊 Analysis",
            "⚙️ Settings"
        ])

        if st.button("🚪 Logout"):
            logout_user(st.session_state.user['userID'])
            st.session_state.logged_in = False
            st.session_state.user = None
            st.rerun()

    # Create header
    create_header()

    # Initialize models in session state
    if 'models_loaded' not in st.session_state:
        try:
            vae, clip, diffusion, noise_scheduler = load_models()
            st.session_state.vae = vae
            st.session_state.clip = clip
            st.session_state.diffusion = diffusion
            st.session_state.noise_scheduler = noise_scheduler
            st.session_state.models_loaded = True
            st.success("✅ Models loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            st.stop()

    # Page routing
    if page == "🎨 Generate Emoji":
        generate_page()
    elif page == "🖼️ Gallery":
        emoji_gallery()
    elif page == "📚 Collections":
        collections_manager()
    elif page == "📊 Analysis":
        analytics_dashboard()
    elif page == "⚙️ Settings":
        settings_page()


def generate_page():
    """Main generation page"""
    st.markdown("### 🎯 Generate Your Emoji")

    # Input section
    col1, col2 = st.columns([2, 1])

    with col1:
        # Check for edit mode
        if 'edit_prompt' in st.session_state:
            default_prompt = st.session_state.edit_prompt
            del st.session_state.edit_prompt
        else:
            default_prompt = ""

        prompt_input = st.text_area(
            "Enter your text prompt:",
            value=default_prompt,
            placeholder="Describe the emoji you want to generate...",
            height=100,
            help="Be descriptive! The more detailed your prompt, the better the result."
        )

        # Style selection
        style = st.selectbox(
            "Style", ["default", "cartoon", "realistic", "abstract", "minimalist"])

        # Generate button
        if st.button("🎨 Generate Emoji", key="generate_btn"):
            if prompt_input.strip():
                with st.spinner("🎨 Generating your emoji... This may take a moment..."):
                    generated_image = inference(prompt_input)
                    if generated_image is not None:
                        # Save prompt and emoji
                        prompt_id = save_prompt(
                            st.session_state.user['userID'], prompt_input)
                        emoji_id = save_generated_emoji(
                            st.session_state.user['userID'],
                            prompt_id,
                            generated_image,
                            style
                        )

                        st.session_state.generated_image = generated_image
                        st.session_state.last_prompt = prompt_input
                        st.session_state.current_emoji_id = emoji_id
                        st.success("✨ Emoji generated successfully!")
                    else:
                        st.error(
                            "❌ Failed to generate emoji. Please try again.")
            else:
                st.warning("⚠️ Please enter a prompt first!")

    with col2:
        st.markdown("#### 💡 Tips for better results:")
        st.markdown("""
        - Be specific and descriptive
        - Include style keywords
        - Mention colors and emotions
        - Try different styles
        """)

    # Display generated image
    if 'generated_image' in st.session_state:
        st.markdown("---")
        st.markdown("### 🖼️ Generated Emoji")

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(
                st.session_state.generated_image,
                caption=f"Generated from: '{st.session_state.last_prompt}'",
                use_container_width=True
            )

        # Action buttons
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if st.button("✏️ Edit Prompt"):
                st.session_state.edit_prompt = st.session_state.last_prompt
                st.rerun()

        with col2:
            rating = st.selectbox("Rate this emoji", [
                                  1, 2, 3, 4, 5], key="new_rating")
            if st.button("⭐ Rate"):
                update_emoji_rating(st.session_state.current_emoji_id, rating)
                st.success("Rating saved!")

        with col3:
            if st.button("❤️ Add to Favorites"):
                toggle_emoji_favorite(st.session_state.current_emoji_id)
                st.success("Added to favorites!")

        with col4:
            # Share buttons
            if st.button("📱 Share"):
                st.info("Share functionality would integrate with social media APIs")


def settings_page():
    """User settings page"""
    st.markdown("### ⚙️ Settings")

    st.markdown("#### 👤 Account Information")
    st.write(f"**Username:** {st.session_state.user['username']}")
    st.write(f"**Email:** {st.session_state.user['email']}")

    st.markdown("#### 🎨 Generation Preferences")
    default_style = st.selectbox(
        "Default Style", ["default", "cartoon", "realistic", "abstract", "minimalist"])
    auto_save = st.checkbox("Auto-save generated emojis")

    if st.button("💾 Save Settings"):
        st.success("Settings saved!")


if __name__ == "__main__":
    main()
