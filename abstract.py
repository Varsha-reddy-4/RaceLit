import argparse
import re
import time
from typing import Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AbstractFetcher/1.0)"}
TIMEOUT = 15
SLEEP_BETWEEN = 0.5  # seconds between requests to be polite


def extract_abstract_from_soup(soup: BeautifulSoup) -> Optional[str]:
    # 1) common meta tags
    for name in ("citation_abstract", "og:description", "description", "dc.description"):
        tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(name)}$", re.I)})
        if not tag:
            tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(name)}$", re.I)})
        if tag and tag.get("content"):
            return tag["content"].strip()

    # 2) look for a visible "Abstract" heading and grab following paragraphs
    for header in soup.find_all(re.compile("^h[1-6]$", re.I)):
        if "abstract" in header.get_text(strip=True).lower():
            # collect following sibling paragraphs up to a stop (next header or empty)
            parts = []
            sib = header.find_next_sibling()
            # if sibling is wrapper (div/section) that contains <p>, search inside
            while sib:
                if sib.name and re.match(r"h[1-6]", sib.name, re.I):
                    break
                text = sib.get_text(separator=" ", strip=True)
                if text:
                    parts.append(text)
                # stop if next sibling looks like a new section title or is long enough
                sib = sib.find_next_sibling()
            if parts:
                return "\n\n".join(parts).strip()

    # 3) heuristic: element with class/id containing 'abstract'
    candidates = soup.find_all(lambda t: t.name in ("div", "section", "p") and (
        (t.get("class") and any(re.search(r"abstract", c, re.I) for c in t.get("class"))) or
        (t.get("id") and re.search(r"abstract", t.get("id"), re.I))
    ))
    if candidates:
        # return longest candidate text
        texts = [c.get_text(separator=" ", strip=True) for c in candidates]
        texts = [t for t in texts if t]
        if texts:
            return max(texts, key=len)

    return None


def extract_keywords_from_soup(soup: BeautifulSoup) -> Tuple[Optional[str], Optional[str]]:
    """Extract author and indexed keywords as they appear on the page.

    Strategy (in order):
    - Read well-known meta tags that often contain keywords.
    - Find headers that explicitly say 'Author keywords', 'Indexed keywords', 'Index terms', or generic 'Keywords'
      and collect following sibling blocks (paragraphs, lists, divs).
    - Look for lists or elements with class/id containing 'kwd' or 'keyword' and parse their items.
    - Look for tag anchors (article tags) and collect their text.

    Returns (author_keywords, indexed_keywords) as semicolon-separated strings or (None, None).
    """
    if not soup:
        return None, None

    def split_items(text: str):
        parts = re.split(r"[,;\n]\s*", text)
        return [p.strip() for p in parts if p and p.strip()]

    found_author = []
    found_indexed = []

    # 1) Meta tags with common names
    author_meta_names = [
        "citation_author_keywords",
        "citation_keywords",
        "prism.keywords",
        "citation_keywords",
    ]
    indexed_meta_names = ["keywords", "dc.subject", "dc.subjects", "prism.category", "article:tag"]

    for name in author_meta_names:
        tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(name)}$", re.I)})
        if not tag:
            tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(name)}$", re.I)})
        if tag and tag.get("content"):
            found_author.extend(split_items(tag["content"]))

    for name in indexed_meta_names:
        tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(name)}$", re.I)})
        if not tag:
            tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(name)}$", re.I)})
        if tag and tag.get("content"):
            found_indexed.extend(split_items(tag["content"]))

    # 2) Headers like 'Author keywords', 'Indexed keywords', 'Keywords', 'Index terms'
    for header in soup.find_all(re.compile(r"^h[1-6]$", re.I)):
        text = header.get_text(" ", strip=True).lower()
        if "keyword" in text or "index term" in text or "index terms" in text:
            # collect following siblings until next header
            parts = []
            sib = header.find_next_sibling()
            # if immediate sibling is a wrapper that contains <ul>/<p>, capture those
            while sib:
                if sib.name and re.match(r"h[1-6]", sib.name, re.I):
                    break
                # lists
                if sib.name in ("ul", "ol"):
                    for li in sib.find_all("li"):
                        parts.append(li.get_text(strip=True))
                else:
                    # paragraphs or divs — get inner text
                    t = sib.get_text(",", strip=True)
                    if t:
                        parts.append(t)
                sib = sib.find_next_sibling()

            if parts:
                # decide whether this header is author or indexed
                if "author" in text:
                    found_author.extend([p for piece in parts for p in split_items(piece)])
                elif "index" in text:
                    found_indexed.extend([p for piece in parts for p in split_items(piece)])
                else:
                    # generic 'Keywords' — treat as author keywords by default (common case)
                    found_author.extend([p for piece in parts for p in split_items(piece)])

    # 3) Look for blocks/lists with class/id containing 'kwd' or 'keyword' or 'keywords'
    keyword_blocks = soup.find_all(lambda t: t.name in ("div", "section", "ul", "ol", "p", "span") and (
        (t.get("class") and any(re.search(r"kwd|keyword|keywords", c, re.I) for c in t.get("class"))) or
        (t.get("id") and re.search(r"kwd|keyword|keywords", t.get("id"), re.I))
    ))
    for b in keyword_blocks:
        # if it's a list, capture li
        items = []
        if b.name in ("ul", "ol"):
            for li in b.find_all("li"):
                items.append(li.get_text(strip=True))
        else:
            # capture spans/anchors inside block that often hold keywords
            inner_spans = b.find_all(lambda t: t.name in ("span", "a") and (t.get("class") or t.get("rel")))
            if inner_spans:
                for s in inner_spans:
                    items.append(s.get_text(strip=True))
            else:
                # fallback to comma/semicolon split of block text
                txt = b.get_text(",", strip=True)
                if txt:
                    items.extend(split_items(txt))

        # determine classification: prefer nearby header
        hdr = b.find_previous(re.compile(r"^h[1-6]$", re.I))
        hdr_text = hdr.get_text(strip=True).lower() if hdr else ""
        if hdr_text and "author" in hdr_text:
            found_author.extend(items)
        elif hdr_text and ("index" in hdr_text or "indexed" in hdr_text):
            found_indexed.extend(items)
        else:
            # ambiguous blocks — assume author keywords (typical presentation)
            found_author.extend(items)

    # 4) Article tag anchors (<a rel='tag'> or class/tag lists)
    for a in soup.find_all("a", attrs={"rel": re.compile(r"tag", re.I)}):
        t = a.get_text(strip=True)
        if t:
            found_indexed.append(t)
    # also anchors with class 'tag' or 'article-tag'
    for a in soup.find_all("a", attrs={"class": re.compile(r"tag|keyword", re.I)}):
        t = a.get_text(strip=True)
        if t:
            found_indexed.append(t)

    # deduplicate while preserving order
    def dedup(seq):
        seen = set()
        out = []
        for s in seq:
            s_clean = s.strip()
            if not s_clean:
                continue
            low = s_clean.lower()
            if low not in seen:
                seen.add(low)
                out.append(s_clean)
        return out

    found_author = dedup(found_author)
    found_indexed = dedup(found_indexed)

    ak = "; ".join(found_author) if found_author else None
    ik = "; ".join(found_indexed) if found_indexed else None
    return ak, ik





def fetch_html(session: requests.Session, url: str) -> Tuple[Optional[str], Optional[BeautifulSoup]]:
    try:
        r = session.get(url, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        return r.url, BeautifulSoup(r.text, "html.parser")
    except Exception:
        return None, None


def fetch_html_selenium(url: str, wait: float = 1.0) -> Tuple[Optional[str], Optional[BeautifulSoup]]:
    """Fetch page using Selenium (headless Chrome) and return final URL and BeautifulSoup.

    This requires `selenium` and `webdriver-manager` to be installed. Keep the import inside
    the function so the script can run without Selenium when not requested.
    """
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.service import Service
        from selenium.webdriver.chrome.options import Options
        from webdriver_manager.chrome import ChromeDriverManager
    except Exception:
        print("Selenium or webdriver-manager not installed. Install with: pip install selenium webdriver-manager")
        return None, None

    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    # Create driver
    try:
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=options)
    except WebDriverException:
        return None, None
    try:
        driver.get(url)
        time.sleep(wait)
        final = driver.current_url
        html = driver.page_source
        return final, BeautifulSoup(html, "html.parser")
    except Exception:
        return None, None
    finally:
        try:
            driver.quit()
        except Exception:
            pass



def extract_from_doi(session: requests.Session, doi: str) -> Tuple[Optional[str], Optional[str], Optional[BeautifulSoup]]:
    if not doi or str(doi).strip().lower() in ("nan", ""):
        return None, None, None
    doi = str(doi).strip()
    try:
        doi_url = f"https://doi.org/{requests.utils.requote_uri(doi)}"
        final, soup = fetch_html(session, doi_url)
        if soup:
            abstract = extract_abstract_from_soup(soup)
            return final, abstract, soup
    except Exception:
        pass
    return None, None, None


def detect_url_column(df: pd.DataFrame) -> Optional[str]:
    # choose column with highest proportion of http-like strings
    best_col = None
    best_prop = 0.0
    for col in df.columns:
        vals = df[col].astype(str).fillna("").head(1000)
        cnt = sum(1 for v in vals if re.search(r"https?://", v))
        prop = cnt / max(1, len(vals))
        if prop > best_prop:
            best_prop = prop
            best_col = col
    return best_col if best_prop >= 0.02 else None


def main():
    parser = argparse.ArgumentParser(description="Extract abstracts from URLs or DOIs in sheet 2 of an Excel file.")
    parser.add_argument("input", help="input Excel file (e.g. input.xlsx)")
    parser.add_argument("--sheet-index", "-s", type=int, default=1, help="zero-based sheet index (default 1 -> second sheet)")
    parser.add_argument("--url-column", "-c", help="name of the column containing URLs (auto-detected if omitted)")
    parser.add_argument("--limit", "-l", type=int, default=None, help="optional: process only first N rows (for testing)")
    parser.add_argument("--output", "-o", help="output Excel path (defaults to <input>_with_abstracts.xlsx)")
    
    args = parser.parse_args()

    out_path = args.output or args.input.rsplit(".", 1)[0] + "_with_abstracts.xlsx"

    # read excel sheet (robustly)
    xl = pd.ExcelFile(args.input, engine="openpyxl")
    sheet_idx = args.sheet_index if 0 <= args.sheet_index < len(xl.sheet_names) else 0
    df = xl.parse(sheet_idx)

    url_col = args.url_column or detect_url_column(df)
    if not url_col:
        print("Could not auto-detect URL column. Pass --url-column with the column name (for example: 'Link').")
        print("Available columns:", list(df.columns))
        return
    print("Using URL column:", url_col)

    # ensure output column exists
    df["extracted_abstract"] = None
    df["extracted_final_url"] = None
    # new keyword columns
    df["author_keywords"] = None
    df["indexed_keywords"] = None
    

    session = requests.Session()
    
    # iterate only over the requested number of rows when a limit is provided
    rows = list(df.index)
    if args.limit:
        rows = rows[: args.limit]
    for idx in tqdm(rows, desc="Processing", unit="row"):
        doi_val = df.at[idx, "DOI"] if "DOI" in df.columns else None
        final, abstract, soup = None, None, None

        # 1) Try the URL present in the chosen URL column first (user requested)
        raw = str(df.at[idx, url_col]) if pd.notna(df.at[idx, url_col]) else ""
        m = re.search(r"https?://[^\s)]+", raw)
        if m:
            url = m.group(0)
            final_url, soup_url = fetch_html(session, url)
            time.sleep(SLEEP_BETWEEN)
            if soup_url:
                soup = soup_url
                final = final_url
                abstract = extract_abstract_from_soup(soup_url)

        # 2) If URL fetch failed to provide a soup/abstract, fall back to DOI resolution
        if (soup is None or not abstract) and pd.notna(doi_val):
            try:
                final_d, abstract_d, soup_d = extract_from_doi(session, doi_val)
                time.sleep(SLEEP_BETWEEN)
                if soup_d and soup is None:
                    # keep URL soup preferentially; use DOI soup only if URL missing
                    soup = soup_d
                if not abstract and abstract_d:
                    abstract = abstract_d
                if not final and final_d:
                    final = final_d
            except Exception:
                pass

        # 3) Extract keywords from the page soup (prefer URL soup)
        author_kws, indexed_kws = (None, None)
        if soup:
            try:
                author_kws, indexed_kws = extract_keywords_from_soup(soup)
            except Exception:
                author_kws, indexed_kws = (None, None)

            

            

        # set results (keep None as NaN when writing, pandas will handle)
        df.at[idx, "extracted_abstract"] = abstract
        df.at[idx, "extracted_final_url"] = final
        df.at[idx, "author_keywords"] = author_kws
        df.at[idx, "indexed_keywords"] = indexed_kws

    # write output (drop a specific helper column if present)
    # default: remove 'extracted_final_url' from exported sheet; change the name below if you prefer
    drop_col = "extracted_final_url"
    df_to_write = df.drop(columns=[drop_col]) if drop_col in df.columns else df.copy()
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_to_write.to_excel(writer, index=False)
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()