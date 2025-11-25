import os
import json
import re
import io
from typing import Any, Dict, Optional
from contextlib import asynccontextmanager
from urllib.parse import urljoin, urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import httpx
from playwright.async_api import async_playwright, Browser
import google.generativeai as genai
from dotenv import load_dotenv
import pandas as pd
from bs4 import BeautifulSoup

# Load environment variables
load_dotenv()

# Configure API credentials and secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QUIZ_SECRET = os.getenv("QUIZ_SECRET")
EMAIL = os.getenv("EMAIL")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

# Configure Gemini API
genai.configure(api_key=GEMINI_API_KEY)

# Global browser instance - initialized on startup, shared across requests
browser: Optional[Browser] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage browser lifecycle"""
    global browser
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(headless=True)
    yield
    await browser.close()
    await playwright.stop()


app = FastAPI(
    title="LLM Analysis Quiz API",
    description="Automated quiz solver using Gemini 2.5 Flash",
    lifespan=lifespan
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Custom exception handler for validation errors.
    
    Converts HTTP 422 validation errors to HTTP 400 as required by project specifications.
    This ensures invalid JSON payloads return the correct status code.
    """
    return JSONResponse(
        status_code=400,
        content={"detail": exc.errors()}
    )


class QuizRequest(BaseModel):
    """Request model for quiz endpoint"""
    email: str
    secret: str
    url: str


class QuizResponse(BaseModel):
    """Response model for quiz submission"""
    email: str
    secret: str
    url: str
    answer: Any


@app.get("/")
async def root():
    """
    Health check endpoint.
    
    Returns:
        JSON response indicating the API is running.
    """
    return {"status": "ok", "message": "LLM Analysis Quiz API is running"}


@app.post("/quiz")
async def solve_quiz(request: QuizRequest):
    """
    Main quiz-solving endpoint.
    
    Receives a quiz task, validates the secret, and initiates the quiz-solving process.
    
    Args:
        request: QuizRequest containing email, secret, and quiz URL
        
    Returns:
        JSON response with total attempts and results for each quiz in the chain
        
    Raises:
        HTTPException: 403 if secret is invalid, 500 if an error occurs during solving
    """
    # Verify secret
    if request.secret != QUIZ_SECRET:
        raise HTTPException(status_code=403, detail="Invalid secret")
    
    try:
        # Solve the quiz chain
        result = await solve_quiz_chain(request.url, request.email, request.secret)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error solving quiz: {str(e)}")


async def solve_quiz_chain(initial_url: str, email: str, secret: str, max_attempts: int = 10):
    """
    Solve a chain of quizzes by following URLs provided in responses.
    
    Args:
        initial_url: Starting quiz URL
        email: User email for submissions
        secret: Secret for authentication
        max_attempts: Maximum number of quizzes to solve (default: 10)
        
    Returns:
        Dictionary containing total attempts and results for each quiz
    """
    current_url = initial_url
    attempts = 0
    results = []
    
    while current_url and attempts < max_attempts:
        attempts += 1
        
        try:
            # Fetch and render the quiz page
            question_text = await fetch_and_render_quiz(current_url)
            
            # Use LLM to analyze the question and generate an answer
            answer = await solve_with_llm(question_text, current_url, email)
            
            # Submit the answer
            submit_url = extract_submit_url(question_text, current_url)
            
            # Submit the answer to the quiz endpoint
            response = await submit_answer(submit_url, email, secret, current_url, answer)
            
            results.append({
                "url": current_url,
                "answer": answer,
                "response": response
            })
            
            # Check response and determine next action
            if response.get("correct"):
                # Answer was correct - move to next URL or finish
                current_url = response.get("url")
                if not current_url:
                    break  # Quiz chain completed
            else:
                # Answer was incorrect - check if we should skip to next URL or retry
                next_url = response.get("url")
                if next_url:
                    current_url = next_url
                else:
                    # Attempt to refine answer based on error feedback
                    answer = await solve_with_llm(
                        question_text, 
                        current_url,
                        email,
                        previous_error=response.get('reason')
                    )
                    response = await submit_answer(submit_url, email, secret, current_url, answer)
                    if response.get("correct"):
                        current_url = response.get("url")
                    else:
                        break  # Unable to solve, exit chain
        
        except Exception as e:
            results.append({
                "url": current_url,
                "error": str(e)
            })
            break
    
    return {
        "total_attempts": attempts,
        "results": results
    }


async def fetch_and_render_quiz(url: str) -> str:
    """
    Fetch and render a quiz page using a headless browser.
    
    Uses Playwright to navigate to the quiz URL, execute JavaScript,
    and extract the rendered content.
    
    Args:
        url: Quiz page URL
        
    Returns:
        Rendered text content with links preserved in markdown format
        
    Raises:
        RuntimeError: If browser is not initialized
    """
    global browser
    
    if not browser:
        raise RuntimeError("Browser not initialized")
    
    page = await browser.new_page()
    
    try:
        # Navigate to the URL
        await page.goto(url, wait_until="networkidle", timeout=30000)
        
        # First try to extract from specific #result div if it exists
        try:
            await page.wait_for_selector("#result", timeout=5000)
            content = await page.inner_html("#result")
            if content:
                # Parse HTML and convert links to markdown format
                soup = BeautifulSoup(content, 'html.parser')
                for link in soup.find_all('a'):
                    href = link.get('href', '')
                    text = link.get_text()
                    link.replace_with(f'[{text}]({href})')
                return soup.get_text()
        except:
            # No #result div found, continue
            pass
        
        # Fallback: extract from entire page body
        html_content = await page.content()
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Convert links to markdown format [text](url)
        for link in soup.find_all('a'):
            href = link.get('href', '')
            text = link.get_text()
            # Make absolute URL if relative
            if href and not href.startswith('http'):
                href = urljoin(url, href)
            link.replace_with(f'[{text}]({href})')
        
        # Extract text content from body
        body = soup.find('body')
        return body.get_text() if body else soup.get_text()
    
    finally:
        await page.close()


def extract_submit_url(question_text: str, current_url: str) -> str:
    """
    Extract the submission URL from the question text using various patterns.
    
    Args:
        question_text: Extracted question text
        current_url: Current quiz URL (used to resolve relative URLs)
        
    Returns:
        Absolute submit URL
        
    Raises:
        ValueError: If no submit URL can be found
    """
    # Get base URL from current URL
    parsed = urlparse(current_url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    
    # Pattern: "POST this JSON to <url>"
    match = re.search(r'POST this JSON to (https?://[^\s]+)', question_text, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Pattern: "Post your answer to <url>"
    match = re.search(r'Post your answer to (https?://[^\s]+)', question_text, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Pattern: markdown link [text](url) containing "submit"
    match = re.search(r'\[([^\]]*submit[^\]]*)\]\(([^)]+)\)', question_text, re.IGNORECASE)
    if match:
        url_part = match.group(2)
        if url_part.startswith('/'):
            return urljoin(base_url, url_part)
        elif url_part.startswith('http'):
            return url_part
        else:
            return urljoin(base_url, url_part)
    
    # Pattern: "POST ... back to [/submit]"
    match = re.search(r'POST.*?(?:back )?to \[([^\]]+)\]', question_text, re.IGNORECASE | re.DOTALL)
    if match:
        url_part = match.group(1).strip()
        if url_part.startswith('/'):
            return urljoin(base_url, url_part)
        elif url_part.startswith('http'):
            return url_part
        else:
            return urljoin(base_url, url_part)
    
    # Look for any URL containing "submit"
    urls = re.findall(r'https?://[^\s<>"\')\]]+', question_text)
    for url in urls:
        if 'submit' in url.lower():
            return url
    
    # Fallback: return the last URL that does not point to data files
    if urls:
        data_extensions = ['.pdf', '.csv', '.json', '.zip', '.xlsx', '.txt']
        filtered_urls = [url for url in urls 
                        if not any(url.lower().endswith(ext) for ext in data_extensions) 
                        and 'scrape-data' not in url.lower()]
        if filtered_urls:
            return filtered_urls[-1]
        return urls[-1]
    
    raise ValueError("Could not find submit URL in question text")


async def solve_with_llm(question_text: str, quiz_url: str, email: str, previous_error: Optional[str] = None) -> Any:
    """
    Use Gemini 2.5 Flash to analyze a quiz question and generate an answer.
    
    Args:
        question_text: The extracted quiz question
        quiz_url: Current quiz URL (for resolving relative URLs)
        email: User email
        previous_error: Optional error message from a previous incorrect answer
        
    Returns:
        The parsed answer (can be number, boolean, string, or JSON object)
    """
    # Parse base URL
    parsed = urlparse(quiz_url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    
    # Detect cutoff values mentioned in the question
    cutoff_match = re.search(r'[Cc]utoff:?\s+(\d+)', question_text)
    cutoff_value = int(cutoff_match.group(1)) if cutoff_match else None
    
    # Find data file URLs in markdown format [text](url.csv)
    data_urls = re.findall(r'\[([^\]]+)\]\(([^)]+\.(?:csv|json|pdf|xlsx|xls|txt|xml))\)', 
                          question_text, re.IGNORECASE)
    
    # Also look for direct data file URLs
    if not data_urls:
        direct_urls = re.findall(r'(https?://[^\s<>"\')]+\.(?:csv|json|pdf|xlsx|xls|txt|xml))', 
                                question_text, re.IGNORECASE)
        data_urls = [(url.split('/')[-1], url) for url in direct_urls]
    
    downloaded_data = {}
    
    # Download and process data files
    for link_text, url in data_urls:
        try:
            # Make absolute URL if relative
            if url.startswith('/'):
                url = urljoin(base_url, url)
            elif not url.startswith('http'):
                url = urljoin(quiz_url, url)
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                
                # Process based on file type
                if url.lower().endswith('.csv'):
                    # Parse CSV - handle both with and without headers
                    try:
                        df = pd.read_csv(io.StringIO(response.text), header=None)
                        # Check if first row looks like data
                        if len(df.columns) == 1 and pd.api.types.is_numeric_dtype(df[0]):
                            pass  # No header, numeric data
                        else:
                            df = pd.read_csv(io.StringIO(response.text))
                    except:
                        df = pd.read_csv(io.StringIO(response.text))
                    
                    # Generate comprehensive summary
                    summary = f"CSV Data Summary:\n"
                    summary += f"Columns: {list(df.columns)}\n"
                    summary += f"Rows: {len(df)}\n"
                    summary += f"First few rows:\n{df.head(10).to_string()}\n"
                    summary += f"Data types: {df.dtypes.to_dict()}\n"
                    
                    # For single-column numeric data, provide statistics
                    if len(df.columns) == 1:
                        col = df.columns[0]
                        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_numeric_dtype(df.iloc[:, 0]):
                            data_col = df.iloc[:, 0]
                            total_sum = int(data_col.sum())
                            summary += f"\n=== EXACT NUMERICAL STATISTICS for column '{col}' ===\n"
                            summary += f"Total Sum (all numbers): {total_sum}\n"
                            summary += f"Mean: {data_col.mean():.2f}\n"
                            summary += f"Min: {int(data_col.min())}\n"
                            summary += f"Max: {int(data_col.max())}\n"
                            summary += f"Count: {len(data_col)}\n"
                            
                            # If cutoff detected, provide filtered statistics
                            if cutoff_value is not None:
                                above = int(data_col[data_col > cutoff_value].sum())
                                below = int(data_col[data_col < cutoff_value].sum())
                                summary += f"\n=== FILTERED STATISTICS (Cutoff = {cutoff_value}) ===\n"
                                summary += f"Sum of numbers ABOVE cutoff (> {cutoff_value}): {above}\n"
                                summary += f"Sum of numbers BELOW cutoff (< {cutoff_value}): {below}\n"
                                summary += f"Count above: {len(data_col[data_col > cutoff_value])}\n"
                                summary += f"Count below: {len(data_col[data_col < cutoff_value])}\n"
                                summary += f"\n CRITICAL: The question mentions a cutoff of {cutoff_value}.\n"
                                summary += f"✓ If asked for sum ABOVE cutoff, answer is: {above}\n"
                                summary += f"✓ If asked for sum BELOW cutoff, answer is: {below}\n"
                            else:
                                summary += f"\n IMPORTANT: If the question asks for the sum of this column, the answer is EXACTLY: {total_sum}\n"
                    
                    downloaded_data[link_text] = summary
                    
                elif url.lower().endswith('.json'):
                    json_data = response.json()
                    downloaded_data[link_text] = f"JSON Data:\n{json.dumps(json_data, indent=2)[:1000]}"
                    
                else:
                    downloaded_data[link_text] = f"File content (first 500 chars):\n{response.text[:500]}"
                    
        except Exception as e:
            downloaded_data[link_text] = f"Error downloading: {str(e)}"
    
    # Handle scraping tasks
    scrape_match = re.search(r'Scrape \[([^\]]+)\](?:\(([^)]+)\))?', question_text, re.IGNORECASE)
    if scrape_match:
        scrape_url = scrape_match.group(2) if scrape_match.group(2) else scrape_match.group(1)
        
        # Make absolute URL
        if scrape_url.startswith('/'):
            scrape_url = urljoin(base_url, scrape_url)
        elif not scrape_url.startswith('http'):
            scrape_url = urljoin(quiz_url, scrape_url)
        
        try:
            scraped_content = await fetch_and_render_quiz(scrape_url)
            
            # Look for answer patterns in scraped content
            code_patterns = [
                r'secret code(?:\s+is)?:?\s*([A-Za-z0-9-]+)',
                r'code(?:\s+is)?:?\s*([A-Za-z0-9-]+)',
                r'answer(?:\s+is)?:?\s*([A-Za-z0-9-]+)',
            ]
            
            for pattern in code_patterns:
                match = re.search(pattern, scraped_content, re.IGNORECASE)
                if match:
                    return match.group(1)
            
            # Add scraped content to context
            question_text = f"{question_text}\n\nScraped content from {scrape_url}:\n{scraped_content[:1000]}"
        except Exception:
            pass  # Ignore scraping errors
    
    # Add downloaded data to question context
    if downloaded_data:
        question_text += "\n\n=== DOWNLOADED DATA ===\n"
        for filename, content in downloaded_data.items():
            question_text += f"\n{filename}:\n{content}\n"
    
    # Create the model
    model = genai.GenerativeModel(
        'gemini-2.5-flash',
        generation_config={
            'temperature': 0.1,
            'top_p': 0.95,
            'top_k': 40,
        }
    )
    
    # Construct the prompt
    prompt = f"""You are an expert data analyst solving a data science quiz. Analyze the following question carefully and provide the precise answer.

Question:
{question_text}

Instructions:
1. Read the question VERY carefully to understand what is being asked.
2. Look for phrases like "POST this JSON to URL with answer: X" - in this case, X is the answer, NOT the URL.
3. If the question asks you to provide "anything you want" or gives you freedom, provide a simple, reasonable answer like "demo answer".
4. If data files (CSV, JSON, etc.) are mentioned, I have downloaded them for you. Use the data provided in the DOWNLOADED DATA section above.
5. **CRITICAL**: If the downloaded data shows "Total Sum" or similar statistics, use those EXACT values. Do NOT recalculate.
6. If it involves calculations (sum, average, count, filtering, etc.), use the statistics I already calculated for you in the downloaded data.
7. For questions involving:
   - **Sums/Totals**: Use the exact "Total Sum" value from the statistics (e.g., 49311832)
   - **Averages/Means**: Use the exact "Mean" value from the statistics
   - **Counts**: Return the exact "Count" value
   - **Yes/No questions**: Return ONLY true or false (lowercase)
   - **Text answers**: Return ONLY the plain text
   - **Secret codes**: Return ONLY the code as a string
   - **Data structures**: Return ONLY a JSON object
8. Return ONLY the answer value, without explanation, markdown formatting, or code blocks.
9. For numerical answers, return just the number (e.g., 12345).
10. For boolean answers, return just true or false (lowercase).
11. For string answers, return the plain text without quotes.
12. **DO NOT perform calculations yourself** - use the exact values I provided in the downloaded data statistics.

"""
    
    if previous_error:
        prompt += f"""
Previous Attempt Failed:
Error: {previous_error}

Please reconsider your approach and provide a corrected answer.
"""
    
    prompt += "\nAnswer (provide only the value, no explanation):"
    
    # Generate response
    try:
        response = model.generate_content(prompt)
        answer_text = response.text.strip()
        
        # Parse the answer into the appropriate type
        answer = parse_answer(answer_text)
        
        return answer
    except Exception as e:
        # Return a fallback answer if LLM fails
        return "Unable to generate answer"


def parse_answer(answer_text: str) -> Any:
    """
    Parse the LLM's text response into the appropriate data type.
    
    Args:
        answer_text: Raw text response from LLM
        
    Returns:
        Parsed answer in the appropriate type
    """
    # Remove markdown code blocks if present
    answer_text = answer_text.strip()
    if answer_text.startswith("```"):
        lines = answer_text.split("\n")
        answer_text = "\n".join(lines[1:-1]) if len(lines) > 2 else lines[1]
        answer_text = answer_text.strip()
    
    # Try to parse as JSON
    try:
        return json.loads(answer_text)
    except:
        pass
    
    # Try to parse as number
    try:
        if '.' in answer_text:
            return float(answer_text)
        return int(answer_text)
    except:
        pass
    
    # Try to parse as boolean
    if answer_text.lower() in ['true', 'false']:
        return answer_text.lower() == 'true'
    
    # Return as string
    return answer_text


async def submit_answer(submit_url: str, email: str, secret: str, quiz_url: str, answer: Any) -> Dict:
    """
    Submit an answer to the quiz endpoint.
    
    Args:
        submit_url: URL to submit the answer to
        email: User email
        secret: Authentication secret
        quiz_url: Original quiz URL
        answer: The parsed answer to submit
        
    Returns:
        JSON response from the server containing correctness and optional next URL
        
    Raises:
        httpx.HTTPStatusError: If the request fails
    """
    payload = {
        "email": email,
        "secret": secret,
        "url": quiz_url,
        "answer": answer
    }
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(submit_url, json=payload)
        response.raise_for_status()
        return response.json()


def main():
    """Run the FastAPI server"""
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()