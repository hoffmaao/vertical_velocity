import json, sys, urllib.request, time
dois = sys.argv[1:]
for doi in dois:
    url = 'https://api.crossref.org/works/' + urllib.parse.quote(doi)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'bibcheck/1.0'}), timeout=30) as r:
            d = json.load(r)['message']
    except Exception as e:
        print('ERR', doi, e); continue
    a = d.get('author', [])
    names = [f"{x.get('family','')}, {x.get('given','')}" for x in a]
    issued = d.get('issued', {}).get('date-parts', [[None]])[0]
    print(json.dumps({'doi': doi, 'title': d.get('title', [''])[0], 'journal': (d.get('container-title') or [''])[0],
                      'volume': d.get('volume'), 'issue': d.get('issue'), 'page': d.get('page'),
                      'article_number': d.get('article-number'), 'year': issued[0], 'n_authors': len(a),
                      'authors_first10': names[:10], 'type': d.get('type'), 'publisher': d.get('publisher')}, ensure_ascii=False))
    time.sleep(0.3)
