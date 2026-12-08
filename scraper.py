import argparse, json, time
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs
from urllib.robotparser import RobotFileParser
import requests
from bs4 import BeautifulSoup

BASE = 'https://ifdb.org/'
START = BASE + 'allnew?reviews='
AGENT = 'IFDBTopicStudy/1.0 (educational research)'
DATA = Path(__file__).parent / 'data' / 'reviews.json'


def parse_review(html, url):
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['script', 'style', 'noscript']):
        tag.decompose()
    title = soup.find('h1')
    heading = soup.find(lambda t: t.name in ('h2','h3','h4') and t.get_text(strip=True) == 'Review')
    if not title or not heading:
        raise ValueError('Review heading or game title missing')
    # Use the single-review page's visible text between header and footer.
    lines = [s.strip() for s in soup.stripped_strings if s.strip()]
    start = lines.index('Review')
    end = next((i for i in range(start+1,len(lines)) if lines[i] in ('Direct link','Log in to comment, rate this review, or mute this user.')), None)
    if end is None:
        raise ValueError('Review footer missing')
    section = lines[start+1:end]
    by = next((i for i,s in enumerate(section) if s == 'by' or s.startswith('by ')), None)
    if by is None:
        raise ValueError('Reviewer missing')
    if section[by] == 'by':
        author = section[by+1]; body_start = by+2
    else:
        author = section[by][3:].strip(); body_start = by+1
    # Remove related-review navigation using its anchor(s), if present.
    if body_start < len(section) and section[body_start].startswith('Related reviews:'):
        related = next((s for s in soup.find_all(string=True) if s.strip().startswith('Related reviews:')), None)
        if related:
            parent = related.parent
            if not parent.find('a') and parent.parent and parent.parent.name in ('div','p','span'):
                candidate = parent.parent
                if len(candidate.get_text(strip=True)) < 300: parent = candidate
            related_lines = list(parent.stripped_strings)
            if section[body_start:body_start+len(related_lines)] == related_lines:
                body_start += len(related_lines)
            else: body_start += 1
    body = ' '.join(section[body_start:]).replace('Spoiler - click to show','').strip(' |')
    if len(body.split()) < 10 or not author:
        raise ValueError('Review too short or missing author')
    return {'game': title.get_text(' ',strip=True), 'reviewer': author, 'review': body, 'source_url': url, 'license': 'CC BY 3.0 US'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000: parser.error('limit must be 1–1000')
    session = requests.Session(); session.headers['User-Agent'] = AGENT
    robot = RobotFileParser(); robot.set_url(BASE+'robots.txt')
    r = session.get(BASE+'robots.txt',timeout=30)
    if r.status_code == 404: robot.parse([])
    else: r.raise_for_status(); robot.parse(r.text.splitlines())
    delay = max(3, robot.crawl_delay(AGENT) or robot.crawl_delay('*') or 0)
    def fetch(url):
        if urlparse(url).netloc != 'ifdb.org' or not robot.can_fetch(AGENT,url):
            raise RuntimeError('URL not permitted: '+url)
        time.sleep(delay)
        response = session.get(url,timeout=30,allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f'Stopped: HTTP {response.status_code} at {url}')
        return response.text
    DATA.parent.mkdir(exist_ok=True)
    rows = json.loads(DATA.read_text(encoding='utf-8')) if DATA.exists() else []
    seen = {row['source_url'] for row in rows}; texts = {row['review'] for row in rows}
    page = START; visited = set()
    while page and len(rows)<args.limit and page not in visited:
        visited.add(page)
        soup = BeautifulSoup(fetch(page),'html.parser')
        links = []
        for a in soup.find_all('a',href=True):
            url = urljoin(page,a['href']).split('#')[0]
            if a.get_text(' ',strip=True).lower() == 'see full review' and 'review' in parse_qs(urlparse(url).query):
                links.append(url)
        if not links: raise RuntimeError('No review links found; check page structure')
        for url in dict.fromkeys(links):
            if url in seen: continue
            html = fetch(url)
            try: row = parse_review(html,url)
            except ValueError as e:
                print('Skipped',url,e); continue
            seen.add(url)
            if row['review'] in texts: continue
            texts.add(row['review']); rows.append(row)
            DATA.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
            print(f'{len(rows)}/{args.limit}: {row["game"]}',flush=True)
            if len(rows)>=args.limit: break
        nxt = next((a for a in soup.find_all('a',href=True) if a.get_text(' ',strip=True).lower()=='next'),None)
        page = urljoin(page,nxt['href']) if nxt else None
    print('Saved',len(rows),'reviews to',DATA)
    if len(rows)<args.limit: print('Requested target not reached.')

if __name__=='__main__': main()
