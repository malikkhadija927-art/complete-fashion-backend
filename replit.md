# AI Fashion Recommendation System

A Flask-based REST API backend for an AI-powered fashion recommendation system. It provides user authentication, profile management, clothing inventory tracking, and AI-driven outfit recommendations.

## Architecture

- **Framework**: Flask (Python)
- **Database**: SQLite (`fashion.db`)
- **AI/ML**: PyTorch neural network + scikit-learn Random Forest models
- **Port**: 5000

## Key Features

- User registration and JWT-style authentication
- Profile management with photo uploads
- Clothing inventory tracking with image uploads
- AI-powered recommendations:
  - Color palette recommendations
  - Outfit type suggestions
  - Coverage preference matching
  - Outfit compatibility scoring (PyTorch model)

## API Endpoints

- `POST /api/auth/register` — User registration
- `POST /api/auth/login` — Login
- `GET /api/auth/me` — Get current user
- `GET/PUT /api/profile` — Profile management
- `POST /api/clothes/add` — Add clothing item
- `GET /api/clothes/list` — List clothes
- `POST /api/recommend/outfit` — Get outfit recommendations
- `POST /api/recommend/score` — Score outfit compatibility

## ML Models

- `model_color_palette.pkl` — Random Forest for color recommendations
- `model_outfit_type.pkl` — Random Forest for outfit type
- `model_coverage.pkl` — Random Forest for coverage
- `outfit_model.pth` — PyTorch neural network for outfit scoring
- `feature_columns.pkl`, `weight_scaler.pkl`, `transform.pkl` — Preprocessing artifacts

## Running

The app starts with `python app.py` and runs on port 5000.

## User Preferences

- Backend-only API project (no frontend)
