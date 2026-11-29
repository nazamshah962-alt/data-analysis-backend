import sqlite3
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
from app.config import settings

DB_PATH = settings.STORAGE_PATH / "datasense.db"

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # Projects table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        active_dataset_id TEXT
    )
    """)
    
    # Datasets table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY,
        project_id TEXT,
        name TEXT NOT NULL,
        file_path TEXT NOT NULL,
        file_format TEXT NOT NULL,
        file_size INTEGER NOT NULL,
        row_count INTEGER,
        column_count INTEGER,
        columns_meta TEXT,
        created_at TEXT NOT NULL,
        current_version_id TEXT
    )
    """)
    
    # Dataset versions table (for immutable history & undo/redo)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS dataset_versions (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        version_number INTEGER NOT NULL,
        file_path TEXT NOT NULL,
        transformation_summary TEXT,
        operation_details TEXT,
        row_count INTEGER,
        column_count INTEGER,
        created_at TEXT NOT NULL
    )
    """)
    
    # Cleaning history table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cleaning_history (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        operation_type TEXT NOT NULL,
        parameters TEXT,
        summary TEXT,
        created_at TEXT NOT NULL
    )
    """)
    
    # Hypothesis experiments table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS hypothesis_experiments (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        version_id TEXT,
        hypothesis_title TEXT NOT NULL,
        research_question TEXT,
        h0 TEXT NOT NULL,
        h1 TEXT NOT NULL,
        independent_var TEXT,
        dependent_var TEXT,
        group_var TEXT,
        test_method TEXT NOT NULL,
        significance_level REAL NOT NULL,
        test_statistic REAL,
        p_value REAL,
        decision TEXT,
        effect_size TEXT,
        assumptions_checked TEXT,
        ai_interpretation TEXT,
        created_at TEXT NOT NULL
    )
    """)
    
    # Machine learning experiments table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ml_experiments (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        version_id TEXT,
        target_column TEXT NOT NULL,
        task_type TEXT NOT NULL,
        algorithm TEXT NOT NULL,
        parameters TEXT,
        features_used TEXT,
        metrics TEXT,
        train_test_split TEXT,
        model_artifact_path TEXT,
        overfitting_analysis TEXT,
        ai_interpretation TEXT,
        created_at TEXT NOT NULL
    )
    """)
    
    # Generated reports table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reports (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        title TEXT NOT NULL,
        report_type TEXT NOT NULL,
        file_path TEXT NOT NULL,
        summary TEXT,
        created_at TEXT NOT NULL
    )
    """)
    
    conn.commit()
    conn.close()

init_db()
