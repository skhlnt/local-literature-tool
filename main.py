# main.py: Main script for the local literature tool

import os
import sys
import hashlib
import json
import re
import requests
from pathlib import Path
import feedparser
from openai import OpenAI
from datetime import datetime, timedelta, timezone
from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- Constants and Configuration ---
WORKSPACE = Path(__file__).parent.resolve()
BG_FILE = WORKSPACE / "science_background.md"
KEYWORDS_FILE = WORKSPACE / "extracted_keywords.json"
SOURCES_FILE = WORKSPACE / "paper_sources.md"
STATE_FILE = WORKSPACE / ".literature_tool_state" # Hidden file to store state
FILTERED_PAPERS_FILE = WORKSPACE / "filtered_papers.json"
PAPER_REPORT_FILE = WORKSPACE / "paper_report.md"

try:
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
except ImportError:
    DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

# Add some configurable parameters at the top
SIMILARITY_THRESHOLD = 0.35  # Lower this to get more, but less relevant, papers
DAYS_BACK = 7  # How many days back to look for papers
MAX_PAPERS_TO_KEEP = 50 # The maximum number of papers to save
MAX_PAPERS_TO_SUMMARIZE = 50 # Max papers to get full text and summarize
MODEL_NAME = "all-MiniLM-L6-v2" # Model for sentence embeddings

def get_file_hash(filepath: Path) -> str:
    """Calculates the SHA256 hash of a file's content."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def load_state() -> dict:
    """Loads the last saved state from the state file."""
    if not STATE_FILE.exists():
        return {}
    with open(STATE_FILE, 'r') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}

def save_state(state: dict):
    """Saves the current state to the state file."""
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)


def parse_background_file(filepath: Path) -> Tuple[str, List[str]]:
    """Parses science_background.md into research interests text and followed authors."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().replace("\r\n", "\n")

    interests_match = re.search(r"##\s*研究兴趣\s*(.*?)(?=\n##\s*关注作者|\Z)", content, re.S)
    authors_match = re.search(r"##\s*关注作者\s*(.*?)(?=\n##\s*|\Z)", content, re.S)

    interests = interests_match.group(1).strip() if interests_match else ""
    authors_block = authors_match.group(1).strip() if authors_match else ""

    authors: List[str] = []
    for line in authors_block.split("\n"):
        cleaned = re.sub(r"^\s*[-*+]\s*", "", line).strip()
        if cleaned:
            authors.append(cleaned)

    return interests, authors

def extract_keywords_and_authors():
    """
    Extracts keywords and authors from the science_background.md file.
    """
    print("🔍 Parsing 'science_background.md' for research interests...")
    interests, authors = parse_background_file(BG_FILE)

    if not interests:
        print("⚠️ Warning: '研究兴趣' section is empty. Cannot find keywords.")
        with open(KEYWORDS_FILE, 'w', encoding='utf-8') as f:
            json.dump({"keywords": [], "authors": authors}, f, ensure_ascii=False, indent=2)
        return

    print("🤖 Calling DeepSeek API to extract keywords and authors...")
    try:
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("Missing DEEPSEEK_API_KEY in config.py or environment")

        prompt = f"""
你是学术助手。请从下面研究兴趣中提取20个关键词。这些关键词要足够具体（有辨识度），相关，并覆盖研究兴趣的各个方向。
严格只返回JSON对象，不要任何额外文本。
JSON格式: {{"keywords": ["k1", "k2", ..., "k20"]}}

研究兴趣:
{interests}
        """
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        keywords = data.get("keywords", [])
        if isinstance(keywords, list):
            keywords = [str(k).strip() for k in keywords if str(k).strip()]
        else:
            keywords = []

        if len(keywords) > 20:
            keywords = keywords[:20]

        with open(KEYWORDS_FILE, 'w', encoding='utf-8') as f:
            json.dump({"keywords": keywords, "authors": authors}, f, ensure_ascii=False, indent=2)

        print(f"✅ Saved keywords/authors to '{KEYWORDS_FILE.name}'.")

    except Exception as e:
        print(f"❌ Error during keyword extraction: {e}")
        with open(KEYWORDS_FILE, 'w', encoding='utf-8') as f:
            json.dump({"keywords": [], "authors": authors}, f, ensure_ascii=False, indent=2)


def find_and_verify_rss_sources():
    """
    Finds relevant RSS sources based on research interests using an LLM,
    verifies them, and saves them to a markdown file.
    """
    print("🔍 Parsing 'science_background.md' for research interests...")
    interests, _ = parse_background_file(BG_FILE)

    if not interests:
        print("⚠️ Warning: '研究兴趣' section is empty. Cannot find RSS sources.")
        # Create an empty file to prevent this from running again
        SOURCES_FILE.touch()
        return

    print("🤖 Calling DeepSeek API to find relevant RSS sources...")
    try:
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("Missing DEEPSEEK_API_KEY in config.py or environment")
        # I will look at paper_sources_backup.md for format reference if it exists.
        # For now, I'll define a clear prompt.
        prompt = f"""
        Based on the following research interests, please act as an expert research assistant and provide a list of top-tier academic journals and preprint servers with their RSS feed URLs.

        Please format the output in Markdown, grouped by publisher or category (like Nature, Science, Cell, bioRxiv, arXiv).
        For each entry, provide the name of the journal and its RSS feed URL in a list item.

        Example Format:
        ```markdown
        # Nature
        - [Nature](https://www.nature.com/nature.rss)
        - [Nature Biotechnology](https://www.nature.com/nbt.rss)

        # arXiv
        - [arXiv Computer Science](http://export.arxiv.org/rss/cs)
        ```

        Research Interests:
        ---
        {interests}
        ---
        """
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=2000,
        )
        llm_output = response.choices[0].message.content
        print("✅ Successfully received RSS source suggestions from API.")

        # Extract URLs from the markdown response
        # Regex to find markdown links like [text](url)
        url_pattern = re.compile(r'\[.*?\]\((https?://[^\s)]+)\)')
        urls = url_pattern.findall(llm_output)
        
        print(f"🔎 Found {len(urls)} potential RSS URLs. Verifying...")
        
        verified_content = []
        # Use the original LLM output structure and just verify the links
        for line in llm_output.split('\n'):
            match = url_pattern.search(line)
            if not match:
                verified_content.append(line)
                continue

            url = match.group(1)
            try:
                # Use a timeout and a specific user-agent
                headers = {'User-Agent': 'LiteratureTool/1.0'}
                res = requests.head(url, timeout=10, allow_redirects=True)
                # Check if the request was successful and content type suggests it's a feed
                if res.status_code == 200 and 'xml' in res.headers.get('Content-Type', ''):
                    print(f"  - ✅ Valid: {url}")
                    verified_content.append(line)
                else:
                    print(f"  - ❌ Invalid (Status: {res.status_code}, Content-Type: {res.headers.get('Content-Type')}): {url}")
            except requests.RequestException as e:
                print(f"  - ❌ Error verifying {url}: {e}")
        
        final_markdown = "\n".join(verified_content)
        with open(SOURCES_FILE, 'w', encoding='utf-8') as f:
            f.write(final_markdown)
        
        print(f"✅ Saved verified RSS sources to '{SOURCES_FILE.name}'.")

    except Exception as e:
        print(f"❌ Error during RSS source discovery: {e}")
        print("Skipping RSS source generation.")
        # Create an empty file to prevent this from running again
        SOURCES_FILE.touch()


def fetch_and_filter_papers():
    """
    Fetches papers from RSS feeds and filters them based on authors and keywords.
    """
    print("📚 Loading keywords, authors, and RSS sources...")
    if not KEYWORDS_FILE.exists() or not SOURCES_FILE.exists():
        print("⚠️ Warning: Keywords or sources file missing. Cannot fetch papers.")
        return

    with open(KEYWORDS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
        keywords = data.get("keywords", [])
        followed_authors = data.get("authors", [])
        followed_authors_lower = [author.lower() for author in followed_authors]

    with open(SOURCES_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
        url_pattern = re.compile(r'\[.*?\]\((https?://[^\s)]+)\)')
        rss_urls = url_pattern.findall(content)

    if not rss_urls:
        print("⚠️ No RSS URLs found in 'paper_sources.md'.")
        return
        
    print(f"📰 Found {len(rss_urls)} RSS feeds. Fetching recent papers...")

    # Load sentence transformer model
    print(f"🤖 Loading sentence embedding model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)
    if keywords:
        print("🧠 Encoding keywords...")
        keyword_embeddings = model.encode(keywords)
    else:
        keyword_embeddings = []
        print("⚠️ No keywords to encode.")


    all_papers = []
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)

    for url in rss_urls:
        print(f"  - Fetching from {url}...")
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries:
                published_time = entry.get("published_parsed") or entry.get("updated_parsed")
                if not published_time:
                    continue

                published_date = datetime(*published_time[:6], tzinfo=timezone.utc)
                if published_date < cutoff_date:
                    continue

                paper = {
                    "title": entry.get("title", "No Title"),
                    "link": entry.get("link", ""),
                    "summary": re.sub('<[^<]+?>', '', entry.get("summary", "")), # Basic HTML tag removal
                    "authors": [author['name'] for author in entry.get("authors", [])],
                    "published": published_date.isoformat(),
                    "source": feed.feed.get("title", url)
                }
                all_papers.append(paper)
        except Exception as e:
            print(f"    ❌ Error fetching or parsing feed: {e}")

    print(f"Found {len(all_papers)} papers from the last {DAYS_BACK} days.")
    if not all_papers:
        return

    print("🔍 Filtering papers by author and keyword similarity...")
    
    filtered_papers = []
    seen_links = set()

    # 1. Filter by followed authors
    for paper in all_papers:
        if paper['link'] in seen_links:
            continue
        
        paper_authors_lower = [author.lower() for author in paper['authors']]
        if any(followed_author in paper_authors_lower for followed_author in followed_authors_lower):
            paper['filter_reason'] = 'Followed Author'
            filtered_papers.append(paper)
            seen_links.add(paper['link'])

    print(f"  - Found {len(filtered_papers)} papers by followed authors.")

    # 2. Filter by keyword similarity (if there are keywords)
    if keywords:
        # Create embeddings for all paper titles and summaries
        paper_texts = [f"{p['title']}. {p['summary']}" for p in all_papers]
        print("🧠 Creating embeddings for paper titles and summaries...")
        paper_embeddings = model.encode(paper_texts, show_progress_bar=True)

        # Calculate cosine similarity
        similarities = cosine_similarity(paper_embeddings, keyword_embeddings)
        
        for i, paper in enumerate(all_papers):
            if paper['link'] in seen_links:
                continue

            # Check if the similarity for any keyword is above the threshold
            if np.max(similarities[i]) >= SIMILARITY_THRESHOLD:
                paper['filter_reason'] = 'Keyword Similarity'
                paper['similarity_score'] = float(np.max(similarities[i]))
                filtered_papers.append(paper)
                seen_links.add(paper['link'])
    
    # Sort by similarity score if available, otherwise keep the order
    filtered_papers.sort(key=lambda p: p.get('similarity_score', 0), reverse=True)

    # Limit to the max number of papers
    final_papers = filtered_papers[:MAX_PAPERS_TO_KEEP]

    print(f"✅ Filtered down to {len(final_papers)} papers.")

    with open(FILTERED_PAPERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_papers, f, ensure_ascii=False, indent=4)
    
    print(f"💾 Saved filtered papers to '{FILTERED_PAPERS_FILE.name}'.")


def get_full_text_with_jina(url: str) -> str:
    """Fetches the full text of a URL using Jina AI Reader."""
    print(f"    - Fetching full text from: {url}")
    try:
        # Jina Reader prepends its own URL
        jina_url = f"https://r.jina.ai/{url}"
        headers = {'User-Agent': 'LiteratureTool/1.0'}
        response = requests.get(jina_url, timeout=60, headers=headers)
        if response.status_code == 200:
            print("    - ✅ Full text fetched successfully.")
            return response.text
        else:
            print(f"    - ⚠️ Jina returned status {response.status_code}.")
            return ""
    except requests.RequestException as e:
        print(f"    - ❌ Failed to fetch from Jina: {e}")
        return ""

def generate_paper_report():
    """
    Generates a markdown report by summarizing filtered papers.
    """
    print("📝 Generating paper report...")
    report_date = datetime.now().strftime('%Y-%m-%d')
    dated_report_file = WORKSPACE / f"paper_report_{report_date}.md"

    def write_both_reports(content: str, mode: str = 'w'):
        with open(dated_report_file, mode, encoding='utf-8') as f:
            f.write(content)
        with open(PAPER_REPORT_FILE, mode, encoding='utf-8') as f:
            f.write(content)

    if not FILTERED_PAPERS_FILE.exists():
        print("⚠️ Warning: Filtered papers file not found. Cannot generate report.")
        return

    with open(FILTERED_PAPERS_FILE, 'r', encoding='utf-8') as f:
        papers = json.load(f)

    if not papers:
        print("ℹ️ No papers to summarize.")
        # Write a placeholder report
        write_both_reports("# Paper Report\n\nNo relevant papers found in this run.\n", mode='w')
        return
    
    # Limit the number of papers to summarize
    papers_to_summarize = papers[:MAX_PAPERS_TO_SUMMARIZE]
    print(f"Summarizing top {len(papers_to_summarize)} papers...")

    # Initialize the report file
    write_both_reports(f"# 论文报告 - {report_date}\n\n", mode='w')
    write_both_reports("以下为根据你的研究兴趣与关注作者筛选后的论文摘要。\n\n", mode='a')

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

    for i, paper in enumerate(papers_to_summarize):
        print(f"\n--- Summarizing paper {i+1}/{len(papers_to_summarize)}: {paper['title']} ---")
        
        jina_content = get_full_text_with_jina(paper['link'])
        if not jina_content or len(jina_content) < 200:
            print("    - ⚠️ Jina content is short or empty; still sending metadata + jina content together.")

        rss_metadata = (
            f"标题: {paper.get('title', '')}\n"
            f"作者: {', '.join(paper.get('authors', []))}\n"
            f"发表时间: {paper.get('published', '')}\n"
            f"来源: {paper.get('source', '')}\n"
            f"链接: {paper.get('link', '')}\n"
            f"RSS摘要: {paper.get('summary', '')}\n"
        )

        prompt = f"""
    你是学术文献助手。请用中文输出简洁摘要（术语可保留英文）。
    输入内容由两部分构成：
    1) RSS 元数据（标题/作者/摘要等）
    2) jina.ai 返回内容（可能是原文，也可能是反爬虫或验证页面）

    请先判断 jina.ai 内容是否有效：
    - 若有效，优先结合其正文信息。
    - 若疑似反爬虫/验证页/无关页面，则主要依据 RSS 元数据与摘要进行总结。

    严格按以下格式输出，不要增加其它小节：

    核心问题，动机，重要性
    • [要点1：1-3句话]
    • [要点2：1-3句话]
    • [要点3：1-3句话]

    技术细节：
    • 输入：[输入数据/材料，1-3句话]
    • 输出：[输出结果，1-3句话]
    • 方法/模型：[关键方法，1-3句话]

    效果：
    • [主要发现/效果，1-3句话]

    要求：
    1. 总长度控制在 180-320 汉字左右。
    2. 不要复述无关背景。
    3. 若信息不足，明确写“摘要信息有限”。

    RSS 元数据：
    ---
    {rss_metadata[:4000]}
    ---

    jina.ai 返回内容：
    ---
    {jina_content[:20000]}
    ---
    """

        try:
            print("    - 🤖 Calling DeepSeek API for summary...")
            response = client.chat.completions.create(
                model="deepseek-reasoner",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=700,
            )
            summary = response.choices[0].message.content

            # Append to report
            section = (
                f"## {i+1}. {paper['title']}\n\n"
                f"- **Link**: [{paper['link']}]({paper['link']})\n"
                f"- **Authors**: {', '.join(paper.get('authors', []))}\n"
                f"- **Published**: {paper['published']}\n"
                f"- **Source**: {paper['source']}\n"
                f"- **Filter Reason**: {paper.get('filter_reason', 'N/A')}\n\n"
                "---\n\n"
                f"{summary}\n\n"
            )
            write_both_reports(section, mode='a')
            
            print("    - ✅ Summary appended to report.")

        except Exception as e:
            print(f"    - ❌ DeepSeek API error: {e}")

    print(f"✅ Report written: {dated_report_file.name} (and updated {PAPER_REPORT_FILE.name})")


def main():
    """Main function to run the literature tool workflow."""
    print("--- Starting Literature Tool ---")

    # 1. Check for science_background.md
    if not BG_FILE.exists():
        print(f"❌ Error: '{BG_FILE.name}' not found.")
        print("Please create this file with your research interests and followed authors.")
        # Create a template file for the user
        template = "## 研究兴趣\n\n(在此处描述您的研究领域、技术和兴趣点...)\n\n## 关注作者\n\n(在此处列出您关注的作者，每行一个)\n- Author Name 1\n- Author Name 2\n"
        with open(BG_FILE, 'w', encoding='utf-8') as f:
            f.write(template)
        print(f"A template file '{BG_FILE.name}' has been created for you.")
        sys.exit(1)

    print(f"✅ Found '{BG_FILE.name}'.")

    # 2. Check for changes in science_background.md
    last_state = load_state()
    last_hash = last_state.get('background_hash')
    current_hash = get_file_hash(BG_FILE)

    background_changed = current_hash != last_hash
    keywords_missing = not KEYWORDS_FILE.exists()
    sources_missing = not SOURCES_FILE.exists()

    if background_changed:
        print("ℹ️ 'science_background.md' has changed since last run.")

    # --- Placeholder for next steps ---

    if background_changed or keywords_missing:
        print("\n[Next Step]: Extract keywords and authors...")
        extract_keywords_and_authors()

    if background_changed or sources_missing:
        print("\n[Next Step]: Find and verify RSS sources...")
        find_and_verify_rss_sources()

    print("\n[Next Step]: Fetch papers from RSS feeds...")
    fetch_and_filter_papers()

    print("\n[Next Step]: Generate paper report...")
    generate_paper_report()

    # Finally, save the new state
    print("\n--- Saving state for next run ---")
    save_state({'background_hash': current_hash})
    print("✅ Workflow finished.")


if __name__ == "__main__":
    main()
