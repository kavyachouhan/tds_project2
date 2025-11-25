# Project 2: LLM Analysis Quiz

This is **Project 2** for the **Tools in Data Science** course at IIT Madras.

## Overview

An automated quiz solver API that uses Gemini 2.5 Flash to solve data science quizzes involving data sourcing, preparation, analysis, and visualization.

## Key Features

- FastAPI server that receives quiz tasks via POST requests
- Secret-based authentication (HTTP 403 for invalid secrets, HTTP 400 for invalid JSON)
- Headless browser (Playwright) for rendering JavaScript-based quiz pages
- LLM-powered question analysis and answer generation using Gemini 2.5 Flash
- Automatic data file downloading and processing (CSV, JSON, PDF, etc.)
- Support for multiple answer types (numbers, booleans, strings, JSON objects)
- Quiz chain following with error handling and retry logic

## License

MIT License. See LICENSE file for details.