import re, sys
for f in sys.argv[1:]:
    t = re.sub(r'\s+', ' ', open(f).read())
    title_end = t.find('Abstract')
    i = t.find('Abstract'); j = t.find('Introduction', i)
    print('=====', f.split('/')[-1]); print('HEAD:', t[:260]); print('ABSTRACT:', t[i:j][:2500]); print()
